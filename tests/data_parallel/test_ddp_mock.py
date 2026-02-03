import unittest
from unittest.mock import MagicMock, patch
import torch
import torch.nn as nn
from prototron.data_parallel.ddp import OverlapBucketDDP


class MockMesh:
    def __init__(self, dp_group="DP_GROUP", tp_rank=0):
        self.dp_group = dp_group
        self.tp_rank = tp_rank

    def get_dp_group(self):
        return self.dp_group

    def get_local_rank(self, dim):
        if dim == "tp":
            return self.tp_rank
        return 0


class TestOverlapBucketDDP(unittest.TestCase):
    def setUp(self):
        self.module = nn.Linear(10, 10)
        self.module.weight.requires_grad = True
        self.module.bias.requires_grad = True

    @patch("prototron.data_parallel.ddp.dist")
    def test_init_sync_broadcast(self, mock_dist):
        # Setup mock
        mock_mesh = MockMesh(dp_group="TEST_DP_GROUP", tp_rank=1)

        # Initialize DDP
        ddp_model = OverlapBucketDDP(self.module, bucket_size_mb=1, mesh=mock_mesh)

        # Check if broadcast was called for each parameter with correct group and src
        # We have 2 parameters (weight, bias)
        self.assertTrue(mock_dist.broadcast.called)
        self.assertEqual(mock_dist.broadcast.call_count, 2)

        # Verify call args
        # dist.broadcast(param, src=src_rank, group=self.dp_group)
        # src_rank should be tp_rank = 1
        # group should be "TEST_DP_GROUP"

        # Check last call
        args, kwargs = mock_dist.broadcast.call_args
        self.assertEqual(kwargs["src"], 1)
        self.assertEqual(kwargs["group"], "TEST_DP_GROUP")

    @patch("prototron.data_parallel.ddp.dist")
    def test_all_reduce_group(self, mock_dist):
        # Setup mock
        mock_mesh = MockMesh(dp_group="TEST_DP_GROUP", tp_rank=0)

        # Initialize DDP
        ddp_model = OverlapBucketDDP(
            self.module, bucket_size_mb=0.00001, mesh=mock_mesh
        )  # Small bucket to force bucket creation

        # Simulate forward/backward
        # We need to manually trigger the hook or simulate backward
        # But easier to just inspect if hooks are registered and what they do.

        # Let's run a fake backward
        # We need to simulate that grad is accumulated.
        # But DDP hooks run on post_accumulate_grad.

        # Create a tiny model and run backward
        input_data = torch.randn(1, 10)
        output = ddp_model(input_data)
        loss = output.sum()

        # Set gradients manually because dist is mocked, so we don't care about actual reduction result yet
        # But we need to ensure all_reduce is CALLED with correct group.

        loss.backward()

        # Check all_reduce calls
        # We expect all_reduce to be called because bucket size is small
        self.assertTrue(mock_dist.all_reduce.called)

        # Check group argument
        # Iterate over all calls to all_reduce
        for call_args in mock_dist.all_reduce.call_args_list:
            args, kwargs = call_args
            self.assertEqual(kwargs["group"], "TEST_DP_GROUP")

    @patch("prototron.data_parallel.ddp.dist")
    def test_finish_synchronization(self, mock_dist):
        mock_mesh = MockMesh(dp_group="TEST_DP_GROUP")
        ddp_model = OverlapBucketDDP(self.module, bucket_size_mb=10, mesh=mock_mesh)

        # Mock get_world_size to return 4
        mock_dist.get_world_size.return_value = 4

        # Manually trigger a bucket handle
        bucket = ddp_model.bucket_list[0]
        mock_handle = MagicMock()
        bucket["handle"] = mock_handle
        bucket["flat_grad"] = torch.zeros(10)
        param = torch.zeros(10)
        param.grad = torch.zeros(10)
        bucket["params"] = [param]

        # Run finish
        ddp_model.finish_gradient_synchronization()

        # Check if get_world_size was called with correct group
        mock_dist.get_world_size.assert_called_with(group="TEST_DP_GROUP")


if __name__ == "__main__":
    unittest.main()
