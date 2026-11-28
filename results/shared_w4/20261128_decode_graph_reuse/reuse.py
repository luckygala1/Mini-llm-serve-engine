"""Experimental one-entry, one-slot graph cache for sequential requests."""
import torch


class SingleSlotGraphCache:
    def __init__(self, runner):
        if runner.gdn_states.capacity != 1:
            raise ValueError("Prototype requires one GDN state slot")
        self.runner = runner
        self.enabled = False
        self.idle = None
        self.get_session = runner._get_graph_session
        self.free_sequence = runner.free_sequence
        runner.decode_graph_stats["reuses"] = 0
        runner._get_graph_session = self.get
        runner.free_sequence = self.free

    def signature(self, session):
        cache, states = self.runner.kv_cache, self.runner.gdn_states
        return (id(self.runner.model), id(cache), id(states),
                cache.k_cache.data_ptr(), cache.v_cache.data_ptr(),
                states.conv.data_ptr(), states.recurrent.data_ptr(),
                session.static_inputs.block_table.shape[1], session.max_window_steps)

    def get(self, batch):
        runner = self.runner
        if not self.enabled or batch.seq_id in runner._graph_sessions or self.idle is None:
            return self.get_session(batch)
        session, signature = self.idle
        self.idle = None
        states = runner.gdn_states
        valid = (session.graph is not None and not session.closed
                 and self.signature(session) == signature
                 and session.static_inputs.block_table.shape[1] == runner.decode_graph_max_blocks
                 and session.max_window_steps == runner.decode_graph_max_window_steps
                 and session.check_finite == runner.check_finite
                 and states.seq_to_slot.get(batch.seq_id) == session.gdn_slot
                 and all(state.initialized for state in states._views[batch.seq_id].values())
                 and torch.cuda.current_stream(session.device).cuda_stream == session.owner_stream_id)
        if not valid:
            session.close()
            return self.get_session(batch)
        session.request_id = batch.seq_id
        session.static_inputs.seq_id = batch.seq_id
        session.static_inputs.metadata.seq_ids[:] = [batch.seq_id]
        session.invalidate_feedback()
        # Treat the next input upload as new even when the new block IDs match.
        session.static_inputs._uploaded_block_ids = None
        runner._graph_sessions[batch.seq_id] = session
        runner.decode_graph_stats["reuses"] += 1
        return session

    def free(self, sequence):
        runner = self.runner
        session = runner._graph_sessions.get(sequence.seq_id)
        if not self.enabled or session is None:
            return self.free_sequence(sequence)
        if runner._pending is not None or runner._token_readback_pending:
            raise RuntimeError("Readback and bookkeeping must finish before detaching a graph")
        if self.idle is not None:
            raise RuntimeError("There can only be one cached graph")
        session._check_live()
        signature = self.signature(session)
        del runner._graph_sessions[sequence.seq_id]
        try:
            self.free_sequence(sequence)
        except BaseException:
            session.close()
            raise
        self.idle = (session, signature)

    def clear(self):
        if self.idle is not None:
            self.idle[0].close()
            self.idle = None
