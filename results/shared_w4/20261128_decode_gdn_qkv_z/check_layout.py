"""Check the row offsets used by the unchanged CUDA GEMV and ordered GEMM."""
import unittest

QKV_ROWS = 10240
Z_ROWS = 6144
K = 5120
ROW_BYTES = K // 2


def ordered_offset(row, byte):
    group_base = byte & ~63
    lane = byte & 31
    half = (byte >> 5) & 1
    return 2 * ((row >> 1) * ROW_BYTES + group_base) + (lane << 2) + ((row & 1) << 1) + half


def gemv_offset(row_pair, group, lane):
    return 2 * (row_pair * ROW_BYTES + group * 64 + 2 * lane)


class LayoutCheck(unittest.TestCase):
    def test_stacked_gemv_gdn_z_addresses(self):
        start = QKV_ROWS * ROW_BYTES
        for pair in range(Z_ROWS // 2):
            for group, lane in ((0, 0), (0, 31), (39, 0), (39, 31)):
                independent = gemv_offset(pair, group, lane)
                merged = gemv_offset(QKV_ROWS // 2 + pair, group, lane)
                self.assertEqual(merged, start + independent)
                self.assertEqual(merged % 4, 0)
                self.assertLessEqual(merged + 4, (QKV_ROWS + Z_ROWS) * ROW_BYTES)

    def test_ordered_gemm_reads_same_rearranged_bytes(self):
        start = QKV_ROWS * ROW_BYTES
        for row in range(Z_ROWS):
            for byte in (0, 1, 31, 32, 63, 64, ROW_BYTES - 32, ROW_BYTES - 1):
                separate = ordered_offset(row, byte)
                merged = ordered_offset(QKV_ROWS + row, byte)
                self.assertEqual(merged, start + separate)
                self.assertLess(merged, (QKV_ROWS + Z_ROWS) * ROW_BYTES)

    def test_split_keeps_complete_pairs_and_groups(self):
        self.assertEqual(QKV_ROWS % 2, 0)
        self.assertEqual(Z_ROWS % 2, 0)
        self.assertEqual(K // 128, 40)
        self.assertEqual(gemv_offset(QKV_ROWS // 2 - 1, 39, 31) + 4, QKV_ROWS * ROW_BYTES)
        self.assertEqual(ordered_offset(QKV_ROWS, 0), QKV_ROWS * ROW_BYTES)
        self.assertEqual(ordered_offset(QKV_ROWS + Z_ROWS - 1, ROW_BYTES - 1),
                         (QKV_ROWS + Z_ROWS) * ROW_BYTES - 1)


if __name__ == "__main__":
    unittest.main()
