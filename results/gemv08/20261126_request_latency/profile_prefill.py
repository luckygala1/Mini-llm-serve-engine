"""Capture only the second 128-token prefill on the original Vec4 arm."""
from pathlib import Path

source = Path(__file__).with_name('long.py')
setup, marker, _ = source.read_text().partition("report = dict(prompt_unit_ids=")
assert marker, 'expected the GEMV-08 long-prompt harness'
exec(compile(setup,str(source),'exec'))
with torch.inference_mode(), patch.object(MLP,'forward',make_forward(False)):
    run_request(128, 90, False, False)
    seq = Sequence(99990,'fixed 128-token profile',ids*8,max_new_tokens=20)
    engine.add_request(seq)
    sample = SamplingParams(temperature=0)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    engine.step(sample)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert len(seq.output_token_ids)==1
    for _ in range(19):
        engine.step(sample)
    assert seq.is_finished and not runner._graph_sessions
    print('generated ids',seq.output_token_ids)
