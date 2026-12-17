import unittest
from triad_voice.backend import OLD, MARKER, patch_checkpoint

class CheckpointPatchTests(unittest.TestCase):
    def test_patch_preserves_surrounding_final_save(self):
        original = "def save():\n    " + OLD + "\n    model.save_pretrained(output)\n"
        patched = patch_checkpoint(original)
        self.assertIn(MARKER, patched)
        self.assertNotIn(OLD, patched)
        self.assertIn("model.save_pretrained(output)", patched)
        self.assertEqual(patch_checkpoint(patched), patched)

    def test_unexpected_source_is_rejected(self):
        with self.assertRaises(RuntimeError):
            patch_checkpoint("pass")

if __name__ == "__main__":
    unittest.main()
