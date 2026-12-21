from pathlib import Path
import unittest
import transcribe


class ParserTests(unittest.TestCase):
    def test_batch_options_preserve_explicit_language_and_review_commands(self):
        self.assertTrue(hasattr(transcribe, 'build_parser'), 'batch CLI not implemented')
        parser = transcribe.build_parser()
        args = parser.parse_args(['one.mp4', 'two.ogg', '--language', 'id', '--beam-size', '8', '--second-pass'])
        self.assertEqual(args.audio, ['one.mp4', 'two.ogg'])
        self.assertEqual(args.language, 'id')
        self.assertEqual(args.beam_size, 8)
        self.assertTrue(args.second_pass)
        args = parser.parse_args(['--review-run', 'output/run', '--segments', '0,2', '--events'])
        self.assertEqual(args.segments, '0,2')
        self.assertTrue(args.events)


if __name__ == '__main__':
    unittest.main()
