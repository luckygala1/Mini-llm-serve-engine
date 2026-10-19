from mini_llm.engine.sequence import Sequence, SequenceStatus


def test_sequence():
    seq = Sequence(
        seq_id=0,
        prompt="hello",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=2,
    )

    assert seq.num_prompt_tokens == 4
    assert seq.num_tokens == 4
    assert seq.num_computed_tokens == 0
    assert seq.status == SequenceStatus.WAITING

    seq.status = SequenceStatus.RUNNING

    seq.append_token(5)

    assert seq.num_tokens == 5
    assert not seq.is_finished

    seq.append_token(6)

    assert seq.num_tokens == 6
    assert seq.is_finished


if __name__ == "__main__":
    test_sequence()
    print("Sequence test passed.")