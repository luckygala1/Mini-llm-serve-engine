"""Check the exact Q/K/GQA grouping, V slice mapping and no-copy views on CPU."""
import torch

from value_width import split_value_views


def main():
    rng = torch.Generator().manual_seed(5090)
    q_base = torch.randn((1, 24, 2, 256), dtype=torch.float64, generator=rng)
    q = q_base[:, :, 1]
    key = torch.randn((4, 37, 1, 256), dtype=q.dtype, generator=rng)
    value = torch.randn(key.shape, dtype=q.dtype, generator=rng)
    bias = torch.full((4, 37), -torch.inf, dtype=q.dtype)
    for group, length in enumerate((21, 25, 32, 36)):
        bias[group, :length] = 0

    q_ref = q.reshape(4, 6, 256)
    scores = (q_ref @ key.squeeze(2).transpose(1, 2)) / 16
    expected = ((scores + bias[:, None, :]).softmax(-1) @ value.squeeze(2)).view(1, 24, 256)

    for count in (1, 2, 4):
        query, keys, values, mask = split_value_views(q, key, value, bias, count)
        assert query.data_ptr() == q.data_ptr()
        assert keys.data_ptr() == key.data_ptr()
        assert values.data_ptr() == value.data_ptr()
        assert mask.data_ptr() == bias.data_ptr()
        if count > 1:
            assert query.stride(2) == keys.stride(2) == 0

        retained = []
        for group in range(4):
            pieces = []
            for split in range(count):
                width = 256 // count
                assert torch.equal(query[group, :, split, :], q_ref[group])
                assert torch.equal(keys[group, :, split, :], key[group, :, 0])
                assert torch.equal(values[group, :, split, :], value[group, :, 0, split*width:(split+1)*width])
                assert torch.equal(mask[group, split, :, :], bias[group].expand(6, -1))
                score = (query[group, :, split] @ keys[group, :, split].T) / 16
                pieces.append((score + mask[group, split]).softmax(-1) @ values[group, :, split])
            retained.append(torch.stack(pieces, dim=1))
        actual = torch.stack(retained).view(1, 24, 256)
        assert torch.allclose(actual, expected, rtol=1e-13, atol=1e-13)
        print(f"PASS value_splits={count} storage, grouping and FP64 output")


if __name__ == "__main__":
    main()
