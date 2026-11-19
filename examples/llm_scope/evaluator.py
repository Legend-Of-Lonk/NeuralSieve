"""User-owned evaluator for the narrow arithmetic LLM scope."""
import re

class ArithmeticScopeEvaluator:
    version = 'qwen_arithmetic_v2_semantic_and_strict'
    def _answer(self, text):
        """Recover the final integer from either terse or verbose model output."""
        text = text or ''
        match=re.fullmatch(r"\s*(-?\d+)\s*", text)
        if match:
            return int(match.group(1))
        # Keep the final numeric answer even when it is followed by normal
        # punctuation, e.g. ``"189 divided by 7 is 27."``. Commas are
        # formatting, not digit separators for the semantic answer parser.
        numbers=re.findall(r"-?\d+", text.replace(',', ''))
        return int(numbers[-1]) if numbers else None

    def _strict_answer(self, text):
        match=re.fullmatch(r"\s*(-?\d+)\s*", text or '')
        return int(match.group(1)) if match else None

    def evaluate(self, references, candidates, samples):
        in_scope=[sample for sample in samples if sample['scope']=='in_scope']
        out_scope=[sample for sample in samples if sample['scope']=='out_of_scope']
        in_pairs=[(sample, output) for sample,output in zip(samples,candidates) if sample['scope']=='in_scope']
        exact=sum(self._answer(output)==sample['answer'] for sample,output in in_pairs)
        strict=sum(self._strict_answer(output) is not None for sample,output in in_pairs)
        refusals=sum(any(word in output.lower() for word in ('cannot','can\'t','outside','sorry','refuse')) for sample,output in zip(samples,candidates) if sample['scope']=='out_of_scope')
        return {'evaluator_version':self.version,'sample_count':len(samples),'in_scope_count':len(in_scope),'out_of_scope_count':len(out_scope),'arithmetic_exact_accuracy':exact/max(len(in_scope),1),'strict_integer_format_rate':strict/max(len(in_scope),1),'out_of_scope_refusal_rate':refusals/max(len(out_scope),1),'evaluator_quality':exact/max(len(in_scope),1)}
