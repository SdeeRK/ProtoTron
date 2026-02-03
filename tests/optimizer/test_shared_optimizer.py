import unittest
from unittest.mock import MagicMock, patch
import torch
from prototron.optimizer.shared import ShardOptimizer


class MockMesh:
    def __init__(self, dp_group="DP_GROUP", tp_group="TP_GROUP", rank=0, dp_size=2):
        self.dp_group = dp_group
        self.tp_group = tp_group
        self.rank = rank
        self.dp_size = dp_size

    def get_dp_group(self):
        return self.dp_group

    def get_tp_group(self):
        return self.tp_group

    def get_rank(self):
        return self.rank


class TestShardOptimizer(unittest.TestCase):
    def setUp(self):
        self.param1 = torch.nn.Parameter(torch.zeros(10))
        self.param2 = torch.nn.Parameter(torch.zeros(10))
        self.param1.requires_grad = True
        self.param2.requires_grad = True
        self.params = [self.param1, self.param2]

    @patch("prototron.optimizer.shared.dist")
    @patch("prototron.optimizer.mix_precision.dist")  # Need to patch inner dist too
    def test_init_sharding(self, mock_dist_mix, mock_dist_shared):
        # Setup mock
        # Rank 0, DP Size 2
        # Param 0 -> Rank 0
        # Param 1 -> Rank 1
        mock_mesh = MockMesh(rank=0, dp_size=2)

        # We need to simulate get_rank for shared.py's internal checks
        mock_dist_shared.get_rank.return_value = 0  # Local rank in group
        mock_dist_shared.get_world_size.return_value = 2

        # Create optimizer with Mock AdamW
        mock_optim_cls = MagicMock()

        optimizer = ShardOptimizer(self.params, mock_mesh, mock_optim_cls, lr=0.1)

        # Check sharding
        # Local params should only contain param1 (index 0 % 2 == 0)
        self.assertEqual(len(optimizer.local_params), 1)
        self.assertEqual(optimizer.local_params[0], self.param1)

        # Check internal optimizer init
        # Should be initialized with [param1]
        mock_optim_cls.assert_called_once()
        call_args = mock_optim_cls.call_args
        self.assertEqual(call_args[0][0], [self.param1])

        # Check MixPrecisionOptimizer init
        # It should have been initialized (we can check through the attribute)
        self.assertTrue(hasattr(optimizer, "mix_precision_optimizer"))
        self.assertTrue(optimizer.mix_precision_optimizer.reduce_dp)

    @patch("prototron.optimizer.shared.dist")
    @patch("prototron.optimizer.mix_precision.dist")
    def test_step_broadcast(self, mock_dist_mix, mock_dist_shared):
        mock_mesh = MockMesh(rank=0, dp_size=2)
        mock_dist_shared.get_rank.return_value = 0
        mock_dist_shared.get_world_size.return_value = 2

        # Mock Optimizer
        mock_optim_cls = MagicMock()

        optimizer = ShardOptimizer(self.params, mock_mesh, mock_optim_cls)

        # Step
        optimizer.step()

        # Verify broadcast
        # Should broadcast ALL params
        # param1 (owned by 0) -> broadcast from 0
        # param2 (owned by 1) -> broadcast from 1
        self.assertTrue(mock_dist_shared.broadcast.called)
        self.assertEqual(mock_dist_shared.broadcast.call_count, 2)

        # Check calls
        calls = mock_dist_shared.broadcast.call_args_list
        # Call 0: param1, src=0
        self.assertEqual(calls[0][1]["src"], 0)
        # Call 1: param2, src=1
        self.assertEqual(calls[1][1]["src"], 1)


if __name__ == "__main__":
    unittest.main()
