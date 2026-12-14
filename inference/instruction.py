"""Instruction formatting for the project's fine-tuned weights; no search calls."""

from evaluate.generation import GenerationConfig

INSTRUCTION_TASKS = frozenset(('definition_instruction', 'multitask_instruction'))


def answer_question(engine, question, *, context=None, seed=42, max_new_tokens=112, cancel_event=None):
    if engine.info.get('task') not in INSTRUCTION_TASKS:
        raise ValueError('This bundle has not been trained for instruction formatting')
    if not isinstance(question, str) or not question.strip() or len(question) > 1500:
        raise ValueError('Question must contain 1 to 1500 characters')
    if context is not None and (not isinstance(context, str) or not context.strip()):
        raise ValueError('Provided context must be nonempty text')
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256:
        raise ValueError('Choose 1 to 256 generated tokens')
    prompt = (f'Đoạn văn: {context.strip()}\n' if context else '') + f'Câu hỏi: {question.strip()}\nTrả lời:'
    length = engine.manifest['batch_contract']['context_length']
    prompt_tokens = len(engine.tokenizer.encode(prompt, add_special_tokens=False).ids) + 1
    if prompt_tokens > length:
        raise ValueError(f'Question and supplied passage exceed the {length}-token context')
    # Never slide the supplied evidence out of the model's window during an answer.
    effective_limit = min(max_new_tokens, length - prompt_tokens + 1)
    config = GenerationConfig(
        max_new_tokens=effective_limit,
        greedy=True,
        valid_utf8=True,
        context_length=length,
        seed=seed,
        use_kv_cache=getattr(engine, 'use_kv_cache', False),
    )
    result = engine.complete(prompt, config, cancel_event=cancel_event)
    if result['stop'] == 'max_new_tokens' and effective_limit < max_new_tokens:
        result['stop'] = 'context_limit'
    return {
        **result,
        'mode': 'project_model_instruction',
        'question': question,
        'supplied_context': context,
        'answer': result['continuation'].strip(),
        'requested_max_new_tokens': max_new_tokens,
        'prompt_preserved': True,
        'retrieval_used': False,
        'knowledge_verified': False,
    }
