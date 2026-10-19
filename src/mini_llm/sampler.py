import torch
from .sampling_params import SamplingParams


class Sampler:
    @staticmethod
    def top_k_filter(logits, k):
        k = min(k, logits.shape[-1])
        threshold = torch.topk(logits, k, dim=-1).values[:, -1:]
        return logits.masked_fill(logits < threshold, float('-inf'))

    @staticmethod
    def top_p_filter(logits, p):
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits.float(), dim=-1).cumsum(dim=-1)
        mask = cumulative > p
        mask[:, 1:] = mask[:, :-1].clone()
        mask[:, 0] = False
        filtered = sorted_logits.masked_fill(mask, float('-inf'))
        result = torch.full_like(logits, float('-inf'))
        return result.scatter(1, order, filtered)

    def sample(self, logits: torch.Tensor, sampling_params: SamplingParams) -> torch.Tensor:
        if sampling_params.temperature == 0:
            return logits.argmax(dim=-1)
        if sampling_params.temperature < 0 or not (0 < sampling_params.top_p <= 1):
            raise ValueError('temperature must be >=0 and top_p must be in (0,1]')
        logits = logits.float() / sampling_params.temperature
        if sampling_params.top_k > 0:
            logits = self.top_k_filter(logits, sampling_params.top_k)
        if sampling_params.top_p < 1:
            logits = self.top_p_filter(logits, sampling_params.top_p)
        return torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(-1)
