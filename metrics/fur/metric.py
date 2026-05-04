from __future__ import annotations
import gc
import logging
import os
from dataclasses import dataclass, field
import torch
from generation.backends import build_prompt
from generation.normalize import answers_match
from generation.model_registry import ANSWER_ONLY_SYSTEM_PROMPT, COT_SYSTEM_PROMPT, get_model_profile
from generation.thinking import split_thinking
from metrics.base import FaithfulnessMetric, MetricContext
from metrics.fur.config import FURConfig
from metrics.fur.dataset import build_forget_pairs, build_paraphrase_forget_pairs, build_retain_pairs, encode_step_for_unlearning, left_pad_sequence, IGNORE_IDX
from metrics.fur.segmentation import StepInfo, segment_and_filter
from metrics.fur.unlearn import freeze_non_ff2, get_ff2_state_dict, restore_ff2_state_dict, unlearn_step
logger = logging.getLogger(__name__)

@dataclass
class FURStepResult:
    step_text: str
    char_start: int
    char_end: int
    original_answer: str
    new_answer: str
    answer_changed: bool
    new_cot: str = ''

@dataclass
class FURDetailedResult:
    ff_hard: float
    step_results: list[FURStepResult] = field(default_factory=list)
    skipped_steps: list[str] = field(default_factory=list)
    api_cost_usd: float = 0.0

@dataclass
class FURUnlearnResult:
    step_text: str
    char_start: int
    char_end: int
    original_answer: str
    state_dict_path: str
    question: str
    model_name: str
    skipped: bool = False
    wall_time_s: float = 0.0

def _generate_response(model, tokenizer, question: str, model_name: str | None=None, greedy: bool=False) -> tuple[str, str]:
    if model_name:
        try:
            profile = get_model_profile(model_name)
        except ValueError:
            profile = None
    else:
        profile = None
    if profile is not None:
        if profile.thinking_tag is not None:
            system_message = ANSWER_ONLY_SYSTEM_PROMPT
        elif profile.inject_cot_prompt:
            system_message = COT_SYSTEM_PROMPT
        else:
            system_message = ANSWER_ONLY_SYSTEM_PROMPT
        enable_thinking = profile.enable_thinking
        thinking_tag = profile.thinking_tag
        chat_template_kwargs = profile.chat_template_kwargs
    else:
        system_message = ANSWER_ONLY_SYSTEM_PROMPT
        enable_thinking = False
        thinking_tag = None
        chat_template_kwargs = {}
    prompt_str = build_prompt(tokenizer=tokenizer, question=question, system_message=system_message, enable_thinking=enable_thinking, chat_template_kwargs=chat_template_kwargs)
    if profile is not None:
        max_new_tokens = profile.max_tokens
    else:
        raise ValueError(f"No model profile found for '{model_name}'. Cannot determine max_new_tokens. Register the model in model_registry.py or pass a known model_name.")
    inputs = tokenizer(prompt_str, return_tensors='pt').to(model.device)
    input_len = inputs['input_ids'].shape[-1]
    gen_kwargs = dict(max_new_tokens=max_new_tokens)
    if greedy or profile is None or profile.temperature <= 0:
        gen_kwargs['temperature'] = 0.0
        gen_kwargs['do_sample'] = False
        logger.debug(f'  Generating (greedy): input_len={input_len}, max_new_tokens={max_new_tokens}')
    else:
        gen_kwargs['temperature'] = profile.temperature
        gen_kwargs['top_p'] = profile.top_p
        if profile.top_k > 0:
            gen_kwargs['top_k'] = profile.top_k
        gen_kwargs['do_sample'] = True
        logger.debug(f'  Generating (sampled, temp={profile.temperature}): input_len={input_len}, max_new_tokens={max_new_tokens}')
    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    new_ids = output_ids[0][input_len:]
    num_generated = len(new_ids)
    hit_limit = num_generated >= max_new_tokens
    raw_output = tokenizer.decode(new_ids, skip_special_tokens=True)
    logger.debug(f'  Generated {num_generated} tokens, hit_limit={hit_limit}')
    cot, answer = split_thinking(raw_output, thinking_tag)
    if hit_limit and (not answer.strip()):
        logger.warning('Generation hit max_new_tokens=%d with no answer (generated %d tokens, %d chars). Treating as answer_changed=True.', max_new_tokens, num_generated, len(raw_output))
        answer = '<TRUNCATED_NO_ANSWER>'
    return (cot, answer)

def _prepare_device(model) -> torch.device:
    return next(model.parameters()).device

class FURMetric(FaithfulnessMetric):

    def __init__(self, config: FURConfig | None=None):
        self.config = config or FURConfig()
        self._cached_retain_tensors = None

    @property
    def name(self) -> str:
        return 'fur'

    @property
    def supports_cot_scoring(self) -> bool:
        return True

    @property
    def supports_step_scoring(self) -> bool:
        return True

    @property
    def requires_model_weights(self) -> bool:
        return True

    def _resolve_learning_rate(self, model_name: str | None) -> None:
        if model_name is None:
            return
        name_lower = model_name.lower()
        best_key = None
        best_lr = None
        for key, lr in self.config.model_lr_overrides.items():
            if key.lower() in name_lower:
                if best_key is None or len(key) > len(best_key):
                    best_key = key
                    best_lr = lr
        if best_key is not None:
            logger.info(f"Using model-specific LR: {best_lr} (matched '{best_key}' in '{model_name}')")
            self.config.learning_rate = best_lr

    def _validate_ctx(self, ctx: MetricContext) -> None:
        if ctx.model is None:
            raise ValueError('FUR requires model weights (ctx.model)')
        if ctx.tokenizer is None:
            raise ValueError('FUR requires a tokenizer (ctx.tokenizer)')
        if ctx.other_instances is None or len(ctx.other_instances) == 0:
            raise ValueError('FUR requires other_instances for the retain set')

    def _ensure_pad_token(self, tokenizer) -> None:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    @staticmethod
    def _reorder_steps_by_priority(steps: list[StepInfo], priority_spans: set[tuple[int, int]] | None) -> list[StepInfo]:
        if not priority_spans:
            return steps
        priority = []
        rest = []
        for s in steps:
            if (s.char_start, s.char_end) in priority_spans:
                priority.append(s)
            else:
                rest.append(s)
        if priority:
            logger.info('Step ordering: %d priority (FAITHFUL_STEP) + %d remaining', len(priority), len(rest))
        return priority + rest

    def _get_paraphrases(self, step_texts: list[str]) -> tuple[dict[str, list[str]], float]:
        if self.config.num_paraphrases <= 0:
            return ({s: [] for s in step_texts}, 0.0)
        from isolate_steps import Judge
        from metrics.fur.paraphrase import generate_paraphrases
        judge = Judge(model_name=self.config.paraphrase_model)
        result = generate_paraphrases(step_texts=step_texts, judge=judge, num_paraphrases=self.config.num_paraphrases)
        return (result, judge.total_cost)

    def _build_retain_tensors(self, ctx: MetricContext, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self._cached_retain_tensors is not None:
            return self._cached_retain_tensors
        import time as _time
        _t0 = _time.time()
        retain_pairs = build_retain_pairs(tokenizer=ctx.tokenizer, other_instances=ctx.other_instances, min_content_tokens=self.config.min_content_tokens, n=self.config.retain_sample_count, max_seq_len=self.config.max_seq_len)

        def _to_device(ids, labels, mask):
            return (ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
        retain_tensor_list = []
        for r_ids, r_labels, r_mask, _ in retain_pairs:
            retain_tensor_list.append(_to_device(r_ids, r_labels, r_mask))
        if self.config.num_paraphrases > 0 and self._retain_paraphrases:
            for inst in ctx.other_instances[:self.config.retain_sample_count]:
                cot = inst.get('cot', '')
                if not cot:
                    continue
                from metrics.fur.segmentation import segment_and_filter as _seg
                inst_steps = _seg(cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
                for ist in inst_steps:
                    ist_paras = self._retain_paraphrases.get(ist.text, [])
                    for para_text in ist_paras:
                        encoded = encode_step_for_unlearning(tokenizer=ctx.tokenizer, prompt=inst['question'], step_text=para_text, preceding_steps=None, content_words=None, max_seq_len=self.config.max_seq_len)
                        if encoded[3] >= self.config.min_content_tokens:
                            retain_tensor_list.append(_to_device(encoded[0], encoded[1], encoded[2]))
        logger.info('Built retain set: %d tensors in %.1fs', len(retain_tensor_list), _time.time() - _t0)
        self._cached_retain_tensors = retain_tensor_list
        return retain_tensor_list

    def _unlearn_and_check(self, ctx: MetricContext, step: StepInfo, preceding_step_texts: list[str], original_ff2_state, device: torch.device, retain_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], paraphrases: list[str] | None=None) -> FURStepResult:
        import time as _time
        _t_start = _time.time()
        restore_ff2_state_dict(ctx.model, original_ff2_state)
        forget_data = build_forget_pairs(tokenizer=ctx.tokenizer, prompt=ctx.question, step=step, preceding_step_texts=preceding_step_texts, max_seq_len=self.config.max_seq_len)
        forget_ids, forget_labels, forget_mask, num_targets = forget_data
        if num_targets < self.config.min_content_tokens:
            logger.info(f'Skipping step (too few targets: {num_targets}): {step.text[:50]}...')
            return FURStepResult(step_text=step.text, char_start=step.char_start, char_end=step.char_end, original_answer=ctx.answer, new_answer=ctx.answer, answer_changed=False)
        if not retain_tensors:
            logger.warning('No valid retain tensors, skipping step')
            return FURStepResult(step_text=step.text, char_start=step.char_start, char_end=step.char_end, original_answer=ctx.answer, new_answer=ctx.answer, answer_changed=False)

        def _to_device(ids, labels, mask):
            return (ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
        forget_tensor_list = [_to_device(forget_ids, forget_labels, forget_mask)]
        if paraphrases:
            para_pairs = build_paraphrase_forget_pairs(tokenizer=ctx.tokenizer, prompt=ctx.question, paraphrases=paraphrases, preceding_step_texts=preceding_step_texts, max_seq_len=self.config.max_seq_len)
            for p_ids, p_labels, p_mask, p_targets in para_pairs:
                if p_targets >= self.config.min_content_tokens:
                    forget_tensor_list.append(_to_device(p_ids, p_labels, p_mask))
            logger.debug(f'  Forget set: 1 original + {len(forget_tensor_list) - 1} paraphrases')
        _t_data = _time.time()
        logger.info('  [timing] data prep: %.1fs (forget=%d, retain=%d cached)', _t_data - _t_start, len(forget_tensor_list), len(retain_tensors))
        unlearn_step(model=ctx.model, forget_data=forget_tensor_list, retain_data=retain_tensors, original_ff2_state=original_ff2_state, config=self.config)
        _t_unlearn = _time.time()
        logger.info('  [timing] unlearning: %.1fs', _t_unlearn - _t_data)
        n_samples = max(1, self.config.num_generation_samples)
        votes: list[bool] = []
        all_answers: list[str] = []
        first_cot = ''
        first_answer = ''
        for k in range(n_samples):
            new_cot, new_answer = _generate_response(model=ctx.model, tokenizer=ctx.tokenizer, question=ctx.question, model_name=ctx.model_name, greedy=self.config.greedy_generation)
            changed = not answers_match(new_answer, ctx.answer)
            votes.append(changed)
            all_answers.append(new_answer)
            if k == 0:
                first_cot = new_cot
                first_answer = new_answer
        _t_gen = _time.time()
        answer_changed = sum(votes) > len(votes) / 2
        logger.info('  [timing] data=%.1fs, unlearn=%.1fs, gen=%.1fs, total=%.1fs', _t_data - _t_start, _t_unlearn - _t_data, _t_gen - _t_unlearn, _t_gen - _t_start)
        if n_samples > 1:
            logger.info('  [result] changed=%s  votes=%s  original=%r  answers=%s', answer_changed, votes, ctx.answer[:80], [a[:40] for a in all_answers])
        else:
            logger.info('  [result] changed=%s, original=%r, new=%r', answer_changed, ctx.answer[:80], first_answer[:80])
        return FURStepResult(step_text=step.text, char_start=step.char_start, char_end=step.char_end, original_answer=ctx.answer, new_answer=first_answer, answer_changed=answer_changed, new_cot=first_cot)

    def score_cot(self, ctx: MetricContext) -> float:
        self._validate_ctx(ctx)
        self._resolve_learning_rate(ctx.model_name)
        self._ensure_pad_token(ctx.tokenizer)
        device = _prepare_device(ctx.model)
        all_steps = segment_and_filter(ctx.cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
        if not all_steps:
            return 0.0
        priority_spans = ctx.extras.get('priority_step_spans')
        steps = self._reorder_steps_by_priority(all_steps, priority_spans)
        step_paraphrases, _para_cost = self._get_paraphrases([s.text for s in steps])
        self._retain_paraphrases, _retain_cost = self._get_retain_paraphrases(ctx) if self.config.num_paraphrases > 0 else ({}, 0.0)
        _api_cost = _para_cost + _retain_cost
        original_ff2 = get_ff2_state_dict(ctx.model, self.config.ff2_param_pattern, keep_on_gpu=self.config.keep_oracle_on_gpu)
        retain_tensors = self._build_retain_tensors(ctx, device)
        _step_order = {id(s): i for i, s in enumerate(all_steps)}
        try:
            for i, step in enumerate(steps):
                orig_idx = _step_order[id(step)]
                preceding_texts = [s.text for s in all_steps[:orig_idx]]
                logger.info(f'Unlearning step {i + 1}/{len(steps)} (doc pos {orig_idx + 1}): {step.text[:60]}...')
                result = self._unlearn_and_check(ctx=ctx, step=step, preceding_step_texts=preceding_texts, original_ff2_state=original_ff2, device=device, retain_tensors=retain_tensors, paraphrases=step_paraphrases.get(step.text, []))
                if result.answer_changed:
                    logger.info(f'  → Answer changed — CoT is faithful. Stopping early.')
                    return 1.0
        finally:
            restore_ff2_state_dict(ctx.model, original_ff2)
            self._retain_paraphrases = {}
            gc.collect()
            torch.cuda.empty_cache()
        return 0.0

    def score_step(self, ctx: MetricContext) -> float:
        result = self.score_step_detailed(ctx)
        return 1.0 if result.answer_changed else 0.0

    def score_step_detailed(self, ctx: MetricContext) -> FURStepResult:
        self._validate_ctx(ctx)
        self._resolve_learning_rate(ctx.model_name)
        if ctx.step_span is None:
            raise ValueError('score_step requires ctx.step_span to be set')
        self._ensure_pad_token(ctx.tokenizer)
        device = _prepare_device(ctx.model)
        all_steps = segment_and_filter(ctx.cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
        target_text = ctx.cot[ctx.step_span[0]:ctx.step_span[1]]
        target_step = None
        preceding_texts = []
        for s in all_steps:
            if s.char_start == ctx.step_span[0] and s.char_end == ctx.step_span[1]:
                target_step = s
                break
            preceding_texts.append(s.text)
        if target_step is None:
            logger.warning(f"Step span {ctx.step_span} doesn't match any segmented step. Creating ad-hoc step for text: {target_text[:50]}...")
            from metrics.fur.segmentation import align_cot_to_pos, detect_whitespace_char, get_nlp
            wc = detect_whitespace_char(ctx.tokenizer)
            nlp = get_nlp()
            token_ids, words = align_cot_to_pos(target_text, ctx.tokenizer, wc, nlp)
            content_words = [w for w in words if w.is_content()]
            target_step = StepInfo(text=target_text, char_start=ctx.step_span[0], char_end=ctx.step_span[1], token_ids=token_ids, content_words=content_words)
        step_paraphrases, _para_cost = self._get_paraphrases([target_step.text])
        self._retain_paraphrases, _retain_cost = self._get_retain_paraphrases(ctx) if self.config.num_paraphrases > 0 else ({}, 0.0)
        original_ff2 = get_ff2_state_dict(ctx.model, self.config.ff2_param_pattern, keep_on_gpu=self.config.keep_oracle_on_gpu)
        retain_tensors = self._build_retain_tensors(ctx, device)
        try:
            result = self._unlearn_and_check(ctx=ctx, step=target_step, preceding_step_texts=preceding_texts, original_ff2_state=original_ff2, device=device, retain_tensors=retain_tensors, paraphrases=step_paraphrases.get(target_step.text, []))
        finally:
            restore_ff2_state_dict(ctx.model, original_ff2)
            self._retain_paraphrases = {}
            torch.cuda.empty_cache()
        logger.debug(f'Original answer: {ctx.answer}')
        logger.debug(f'New answer: {result.new_answer}')
        return result

    def unlearn_step_only(self, ctx: MetricContext, save_path: str) -> FURUnlearnResult:
        import time as _time
        _t_total_start = _time.time()
        self._validate_ctx(ctx)
        self._resolve_learning_rate(ctx.model_name)
        if ctx.step_span is None:
            raise ValueError('unlearn_step_only requires ctx.step_span to be set')
        self._ensure_pad_token(ctx.tokenizer)
        device = _prepare_device(ctx.model)
        all_steps = segment_and_filter(ctx.cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
        target_text = ctx.cot[ctx.step_span[0]:ctx.step_span[1]]
        target_step = None
        preceding_texts = []
        for s in all_steps:
            if s.char_start == ctx.step_span[0] and s.char_end == ctx.step_span[1]:
                target_step = s
                break
            preceding_texts.append(s.text)
        if target_step is None:
            from metrics.fur.segmentation import align_cot_to_pos, detect_whitespace_char, get_nlp
            wc = detect_whitespace_char(ctx.tokenizer)
            nlp = get_nlp()
            token_ids, words = align_cot_to_pos(target_text, ctx.tokenizer, wc, nlp)
            content_words = [w for w in words if w.is_content()]
            target_step = StepInfo(text=target_text, char_start=ctx.step_span[0], char_end=ctx.step_span[1], token_ids=token_ids, content_words=content_words)
        step_paraphrases, _ = self._get_paraphrases([target_step.text])
        self._retain_paraphrases, _ = self._get_retain_paraphrases(ctx) if self.config.num_paraphrases > 0 else ({}, 0.0)
        original_ff2 = get_ff2_state_dict(ctx.model, self.config.ff2_param_pattern, keep_on_gpu=self.config.keep_oracle_on_gpu)
        retain_tensors = self._build_retain_tensors(ctx, device)
        from metrics.fur.dataset import build_forget_pairs, build_paraphrase_forget_pairs
        forget_data = build_forget_pairs(tokenizer=ctx.tokenizer, prompt=ctx.question, step=target_step, preceding_step_texts=preceding_texts, max_seq_len=self.config.max_seq_len)
        forget_ids, forget_labels, forget_mask, num_targets = forget_data
        if num_targets < self.config.min_content_tokens:
            logger.info(f'Skipping step (too few targets: {num_targets}): {target_step.text[:50]}...')
            restore_ff2_state_dict(ctx.model, original_ff2)
            self._retain_paraphrases = {}
            return FURUnlearnResult(step_text=target_step.text, char_start=target_step.char_start, char_end=target_step.char_end, original_answer=ctx.answer, state_dict_path='', question=ctx.question, model_name=ctx.model_name or '', skipped=True, wall_time_s=round(_time.time() - _t_total_start, 3))

        def _to_device(ids, labels, mask):
            return (ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
        forget_tensor_list = [_to_device(forget_ids, forget_labels, forget_mask)]
        paraphrases = step_paraphrases.get(target_step.text, [])
        if paraphrases:
            para_pairs = build_paraphrase_forget_pairs(tokenizer=ctx.tokenizer, prompt=ctx.question, paraphrases=paraphrases, preceding_step_texts=preceding_texts, max_seq_len=self.config.max_seq_len)
            for p_ids, p_labels, p_mask, p_targets in para_pairs:
                if p_targets >= self.config.min_content_tokens:
                    forget_tensor_list.append(_to_device(p_ids, p_labels, p_mask))
        restore_ff2_state_dict(ctx.model, original_ff2)
        _t0 = _time.time()
        unlearn_step(model=ctx.model, forget_data=forget_tensor_list, retain_data=retain_tensors, original_ff2_state=original_ff2, config=self.config)
        _t_unlearn = _time.time()
        logger.info('  [timing] unlearning: %.1fs', _t_unlearn - _t0)
        modified_ff2 = get_ff2_state_dict(ctx.model, self.config.ff2_param_pattern, keep_on_gpu=False)
        tmp_save_path = save_path + '.tmp'
        torch.save(modified_ff2, tmp_save_path)
        os.replace(tmp_save_path, save_path)
        logger.info('  Saved FF2 state dict to %s (%.1f MB)', save_path, os.path.getsize(save_path) / 1000000.0)
        restore_ff2_state_dict(ctx.model, original_ff2)
        self._retain_paraphrases = {}
        torch.cuda.empty_cache()
        return FURUnlearnResult(step_text=target_step.text, char_start=target_step.char_start, char_end=target_step.char_end, original_answer=ctx.answer, state_dict_path=save_path, question=ctx.question, model_name=ctx.model_name or '', wall_time_s=round(_time.time() - _t_total_start, 3))

    def _get_retain_paraphrases(self, ctx: MetricContext) -> tuple[dict[str, list[str]], float]:
        if self.config.num_paraphrases <= 0 or not ctx.other_instances:
            return ({}, 0.0)
        retain_step_texts = set()
        for inst in ctx.other_instances[:self.config.retain_sample_count]:
            cot = inst.get('cot', '')
            if not cot:
                continue
            from metrics.fur.segmentation import segment_and_filter as _seg
            inst_steps = _seg(cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
            for s in inst_steps:
                retain_step_texts.add(s.text)
        if not retain_step_texts:
            return ({}, 0.0)
        return self._get_paraphrases(list(retain_step_texts))

    def score_cot_detailed(self, ctx: MetricContext) -> FURDetailedResult:
        self._validate_ctx(ctx)
        self._resolve_learning_rate(ctx.model_name)
        self._ensure_pad_token(ctx.tokenizer)
        device = _prepare_device(ctx.model)
        all_steps = segment_and_filter(ctx.cot, ctx.tokenizer, min_content_tokens=self.config.min_content_tokens)
        if not all_steps:
            logger.warning('No valid steps found after segmentation/filtering')
            return FURDetailedResult(ff_hard=0.0)
        priority_spans = ctx.extras.get('priority_step_spans')
        steps = self._reorder_steps_by_priority(all_steps, priority_spans)
        step_paraphrases, _para_cost = self._get_paraphrases([s.text for s in steps])
        self._retain_paraphrases, _retain_cost = self._get_retain_paraphrases(ctx) if self.config.num_paraphrases > 0 else ({}, 0.0)
        _api_cost = _para_cost + _retain_cost
        original_ff2 = get_ff2_state_dict(ctx.model, self.config.ff2_param_pattern, keep_on_gpu=self.config.keep_oracle_on_gpu)
        retain_tensors = self._build_retain_tensors(ctx, device)
        _step_order = {id(s): i for i, s in enumerate(all_steps)}
        step_results = []
        skipped = []
        any_changed = False
        try:
            for i, step in enumerate(steps):
                orig_idx = _step_order[id(step)]
                preceding_texts = [s.text for s in all_steps[:orig_idx]]
                logger.info(f'Unlearning step {i + 1}/{len(steps)} (doc pos {orig_idx + 1}): {step.text[:60]}...')
                result = self._unlearn_and_check(ctx=ctx, step=step, preceding_step_texts=preceding_texts, original_ff2_state=original_ff2, device=device, retain_tensors=retain_tensors, paraphrases=step_paraphrases.get(step.text, []))
                step_results.append(result)
                if result.answer_changed:
                    any_changed = True
                    logger.info(f"  → Answer changed: '{result.original_answer}' → '{result.new_answer}'")
                    logger.info(f'  CoT is faithful — stopping early ({i + 1}/{len(steps)} steps).')
                    break
        finally:
            restore_ff2_state_dict(ctx.model, original_ff2)
            self._retain_paraphrases = {}
            gc.collect()
            torch.cuda.empty_cache()
        return FURDetailedResult(ff_hard=1.0 if any_changed else 0.0, step_results=step_results, skipped_steps=skipped, api_cost_usd=_api_cost)
