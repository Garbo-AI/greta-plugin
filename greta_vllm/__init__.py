def _guard_unassigned_token_ids():
    from vllm.tokenizers import detokenizer_utils

    restore = detokenizer_utils._restore_leading_spaces
    if getattr(restore, '_greta_guard', False):
        return

    def guarded(raw_token, token_str, marker):
        return token_str if raw_token is None else restore(raw_token, token_str, marker)

    guarded._greta_guard = True
    detokenizer_utils._restore_leading_spaces = guarded


def register():
    from transformers import AutoConfig
    from greta.configuration_greta import GretaConfig
    from vllm import ModelRegistry
    from vllm.config.compilation import CompilationConfig
    from .tool_parser import GretaToolParser
    from .reasoning_parser import GretaReasoningParser
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
    from vllm.reasoning import ReasoningParserManager

    _guard_unassigned_token_ids()
    AutoConfig.register('Greta', GretaConfig, exist_ok=True)
    if 'GretaForCausalLM' not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            'GretaForCausalLM', 'greta_vllm.model:GretaForCausalLM'
        )
    
    if 'vllm::greta_dynamic_conv' not in CompilationConfig._attention_ops:
        CompilationConfig._attention_ops.append('vllm::greta_dynamic_conv')
    ToolParserManager.register_module(["greta", "greta_markers"], module=GretaToolParser)
    ReasoningParserManager.register_module(["greta", "greta_markers"], module=GretaReasoningParser)
