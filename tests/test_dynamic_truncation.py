import unittest
from intent_study.dynamic_truncation import (
    HEAD_TAIL, TASK_PRIORITY, head_tail_positions, select, task_priority_positions,
)


class DynamicTruncationTests(unittest.TestCase):
    def fixture(self, text):
        return list(range(len(text) + 2)), [(0, 0)] + [(i, i + 1) for i in range(len(text))] + [(0, 0)]

    def test_short_input_is_unchanged(self):
        text = "请提取姓名"
        ids, offsets = self.fixture(text)
        for strategy in (HEAD_TAIL, TASK_PRIORITY):
            result = select(text, ids, offsets, strategy)
            self.assertEqual(result.ids, ids)
            self.assertEqual(result.positions, tuple(range(len(ids))))

    def test_baseline_exact_positions(self):
        positions = head_tail_positions(2000)
        self.assertEqual(positions, (0, *range(1, 614), *range(1590, 2000)))

    def test_middle_task_and_constraints_retained(self):
        text = "背景材料" * 450 + "【交付任务】请提取姓名为张三。必须只返回姓名，不得改动格式。" + "后续材料" * 450
        ids, offsets = self.fixture(text)
        selection = select(text, ids, offsets)
        begin = text.index("【交付任务】")
        end = text.index("。", text.index("不得")) + 1
        self.assertTrue(set(range(begin + 1, end + 1)) <= set(selection.positions))
        self.assertEqual(len(selection.ids), 1024)
        self.assertEqual(selection.positions, tuple(sorted(set(selection.positions))))
        self.assertEqual((selection.ids[0], selection.ids[-1]), (ids[0], ids[-1]))

    def test_large_unmarked_input_and_limits(self):
        for count in (1023, 1024, 1025, 10000, 100000):
            text = "材料" * (count // 2) + "A" * (count % 2)
            ids, offsets = self.fixture(text)
            positions = task_priority_positions(text, offsets)
            self.assertEqual(len(positions), min(len(ids), 1024))
            self.assertEqual(positions, tuple(sorted(set(positions))))

    def test_bad_strategy(self):
        ids, offsets = self.fixture("任务")
        with self.assertRaises(ValueError):
            select("任务", ids, offsets, "unknown")


if __name__ == "__main__":
    unittest.main()
