from mini_llm.engine.sequence import Sequence
from mini_llm.engine.scheduler import Scheduler


def test_scheduler_token_budget():

    scheduler = Scheduler(
        max_num_seqs=3,
        max_num_batched_tokens=8,
    )

    seq_a = Sequence(
        seq_id=0,
        prompt="A",
        prompt_token_ids=[1],
    )

    seq_b = Sequence(
        seq_id=1,
        prompt="B",
        prompt_token_ids=[2],
    )

    seq_c = Sequence(
        seq_id=2,
        prompt="C",
        prompt_token_ids=list(range(20)),
    )

    scheduler.add_sequence(seq_a)
    scheduler.add_sequence(seq_b)
    scheduler.add_sequence(seq_c)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {
        0: 1,
        1: 1,
        2: 6,
    }

    assert output.total_num_scheduled_tokens == 8

    scheduler.mark_computed(output)

    assert seq_a.num_computed_tokens == 1
    assert seq_b.num_computed_tokens == 1
    assert seq_c.num_computed_tokens == 6

    assert seq_a.num_uncomputed_tokens == 0
    assert seq_b.num_uncomputed_tokens == 0
    assert seq_c.num_uncomputed_tokens == 14

    print("Scheduler V0 test passed.")


if __name__ == "__main__":
    test_scheduler_token_budget()