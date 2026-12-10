import unittest
from types import SimpleNamespace

import torch

from .full_stream import MODES, pair_frames, replay
from .run import positions, tiny


class StreamingPairsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_queries_at_both_halves_and_after_wrap(self):
        torch.manual_seed(17)
        net = tiny()
        model = SimpleNamespace(model=SimpleNamespace(language_model=net.model), lm_head=net.lm_head)

        def part(value):
            ids = torch.tensor([[value, value + 1]])
            return net.model.embed_tokens(ids), positions(ids, 2 * value)

        frames = [part(i) for i in range(1, 8)]
        pairs = pair_frames(frames)
        probes = {i: [(str(i), part(i + 12), "ABCD", [2, 3, 4, 5])] for i in range(1, 8)}
        results = {}
        for mode in MODES:
            result, _ = replay(model, part(0), frames, pairs, probes, 4, mode)
            results[mode] = result
            self.assertEqual(len(result), 7)
            # Intermediate queries do not persist into the next question.
            last, _ = replay(model, part(0), frames, pairs, {7: probes[7]}, 4, mode)
            torch.testing.assert_close(result["7", 7][1], last["7", 7][1])
            # Changing the unseen second frame cannot affect an odd-time answer.
            changed = frames[:5] + [part(24)] + frames[6:]
            altered, _ = replay(model, part(0), changed, pair_frames(changed), {5: probes[5]}, 4, mode)
            torch.testing.assert_close(result["5", 5][1], altered["5", 5][1])
        for key in results["tree"]:
            torch.testing.assert_close(
                results["tree"][key][1], results["scan"][key][1], atol=2e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                results["recompute"][key][1],
                results["recompute_each_block"][key][1],
                atol=2e-6,
                rtol=1e-6,
            )
