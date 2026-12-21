"""Pure transcript heuristics and conservative rendering; no inference."""
from copy import deepcopy
import importlib
import unittest


def row(**changes):
    result = {'id': 0, 'start': 0.0, 'end': 2.0, 'text': 'nggak apa-apa, yo wis',
              'avg_logprob': -0.3, 'compression_ratio': 1.2, 'no_speech_prob': 0.1,
              'words': [{'word': 'nggak', 'start': 0.0, 'end': 0.5, 'probability': 0.9}]}
    result.update(changes)
    return result


class QualityTests(unittest.TestCase):
    def test_low_confidence_metrics_flag_deep_copies(self):
        quality = importlib.import_module('scripts.quality')
        source = [row(avg_logprob=-1.01, compression_ratio=2.41, no_speech_prob=0.61,
                      words=[{'word': 'yo', 'start': 0, 'end': 1, 'probability': 0.54}],
                      alternatives=[{'text': 'lha yo'}])]
        original = deepcopy(source)
        flagged = quality.flag_segments(source, 2)
        self.assertEqual(set(flagged[0]['flags']), {'low_avg_logprob', 'low_word_probability',
                                                  'high_compression_ratio', 'high_no_speech_prob'})
        flagged[0]['words'][0]['word'] = 'edited'
        flagged[0]['alternatives'][0]['text'] = 'changed'
        self.assertEqual(source, original)

    def test_thresholds_are_strict_and_configurable(self):
        quality = importlib.import_module('scripts.quality')
        segments = [row(avg_logprob=-1.0, compression_ratio=2.4, no_speech_prob=0.6,
                        words=[{'word': 'yo', 'probability': 0.55}])]
        self.assertEqual(quality.flag_segments(segments, 2)[0]['flags'], [])
        thresholds = {'avg_logprob': -0.5, 'word_probability': 0.7,
                      'compression_ratio': 2.0, 'no_speech_prob': 0.3}
        self.assertEqual(len(quality.flag_segments(segments, 2, thresholds)[0]['flags']), 4)
        self.assertEqual(quality.flag_segments([row(words=[], avg_logprob=None)], 2)[0]['flags'], [])
        self.assertEqual(quality.flag_segments([], 10), [])

    def test_repeated_sentences_are_normalized_across_and_within_segments(self):
        from scripts.quality import flag_segments
        segments = [row(text='Yo wis, ngono. liyane'),
                    row(id=1, start=2, end=4, text='YO WIS NGONO!'),
                    row(id=2, start=4, end=6, text='Aku ora ngerti. aku ora ngerti!'),
                    row(id=3, start=6, end=8, text='Jeneng iki beda tenan.')]
        flagged = flag_segments(segments, 8)
        self.assertTrue(all('repeated_sentence' in r['flags'] for r in flagged[:3]))
        self.assertNotIn('repeated_sentence', flagged[3]['flags'])
        self.assertEqual([r['text'] for r in flagged], [r['text'] for r in segments])

    def test_long_leading_internal_and_trailing_gaps_include_review_ranges(self):
        from scripts.quality import flag_segments
        segments = [row(start=9, end=10), row(id=1, start=20, end=21, text='isih ana')]
        flagged = flag_segments(segments, 31)
        self.assertIn('leading_gap', flagged[0]['flags'])
        self.assertEqual(flagged[0]['review_gaps'], [{'start': 0.0, 'end': 9.0, 'kind': 'leading'}])
        self.assertIn('abnormal_gap', flagged[1]['flags'])
        self.assertIn('trailing_gap', flagged[1]['flags'])
        self.assertEqual(flagged[1]['review_gaps'], [
            {'start': 10.0, 'end': 20.0, 'kind': 'internal'},
            {'start': 21.0, 'end': 31.0, 'kind': 'trailing'}])
        relaxed = flag_segments(segments, 31, {'gap_seconds': 10})
        self.assertTrue(all(not r['flags'] for r in relaxed))

    def test_gap_detection_uses_timeline_union_without_reordering_rows(self):
        from scripts.quality import flag_segments
        segments = [row(id=2, start=12, end=13, text='telu'),
                    row(id=0, start=0, end=20, text='siji'),
                    row(id=1, start=1, end=2, text='loro')]
        flagged = flag_segments(segments, 28)
        self.assertEqual([r['id'] for r in flagged], [2, 0, 1])
        self.assertTrue(all(not r['flags'] for r in flagged))
        single = flag_segments([row(start=8, end=10)], 18)
        self.assertEqual(single[0]['flags'], [])

    def test_rendering_preserves_raw_wording_and_only_formats_surface_text(self):
        from scripts.quality import render_transcripts
        source = [row(start=65.125, end=67.75, text='  nggak   apa-apa,\n yo wis  '),
                  row(id=1, start=67.75, end=69, text='lha API kuwi Majapahit! yo ngono')]
        original = deepcopy(source)
        rendered = render_transcripts(source)
        self.assertEqual(set(rendered), {'raw_transcript', 'formatted_transcript', 'subtitles', 'uncertain_segments'})
        self.assertEqual(rendered['raw_transcript'], source[0]['text'] + '\n' + source[1]['text'])
        self.assertEqual(rendered['formatted_transcript'], 'Nggak apa-apa, yo wis.\nLha API kuwi Majapahit! Yo ngono.')
        self.assertIn('1\n00:01:05,125 --> 00:01:07,750\nNggak apa-apa, yo wis.', rendered['subtitles'])
        self.assertIn('2\n00:01:07,750 --> 00:01:09,000', rendered['subtitles'])
        self.assertEqual(rendered['uncertain_segments'], '')
        self.assertEqual(source, original)
        self.assertEqual(render_transcripts([]), dict.fromkeys(rendered, ''))

    def test_uncertain_text_has_markers_timestamps_reasons_and_candidates(self):
        from scripts.quality import flag_segments, render_transcripts
        source = [row(start=12.25, end=14.5, text='mbok  menawa Mataram', avg_logprob=-1.2,
                      alternatives=['mbok menawa Mentaram', {'text': 'Mataram kuna', 'score': 0.4}])]
        original = deepcopy(source)
        rendered = render_transcripts(flag_segments(source, 14.5))
        self.assertEqual(rendered['raw_transcript'], 'mbok  menawa Mataram')
        self.assertIn('[kurang jelas: mbok menawa Mataram]', rendered['formatted_transcript'])
        self.assertIn('00:00:12,250 --> 00:00:14,500', rendered['formatted_transcript'])
        self.assertIn('[kurang jelas: mbok menawa Mataram]', rendered['subtitles'])
        review = rendered['uncertain_segments']
        for expected in ['00:00:12,250', '00:00:14,500', 'low_avg_logprob', 'heuristik',
                         'mbok menawa Mentaram', 'Mataram kuna']:
            self.assertIn(expected, review)
        self.assertEqual(source, original)

    def test_empty_and_explicit_unintelligible_text_are_not_invented(self):
        from scripts.quality import flag_segments, render_transcripts
        source = [row(text=' \t '), row(id=1, start=2, end=3, text='???', unintelligible=True)]
        flagged = flag_segments(source, 3)
        self.assertIn('unintelligible', flagged[0]['flags'])
        self.assertIn('unintelligible', flagged[1]['flags'])
        rendered = render_transcripts(flagged)
        self.assertEqual(rendered['raw_transcript'], ' \t \n???')
        self.assertEqual(rendered['formatted_transcript'].count('[tidak terdengar jelas]'), 2)
        self.assertIn('[tidak terdengar jelas]', rendered['subtitles'])
        self.assertIn('unintelligible', rendered['uncertain_segments'])
        self.assertIn('???', rendered['uncertain_segments'], 'Original candidates remain available in review')

    def test_gap_reviews_include_the_missing_audio_interval(self):
        from scripts.quality import flag_segments, render_transcripts
        rendered = render_transcripts(flag_segments([row(start=10, end=12)], 23))
        review = rendered['uncertain_segments']
        self.assertIn('00:00:00,000 --> 00:00:10,000', review)
        self.assertIn('00:00:12,000 --> 00:00:23,000', review)
        self.assertIn('leading_gap', review)
        self.assertIn('trailing_gap', review)

    def test_only_explicit_human_confirmation_uses_review_text_and_clears_flags(self):
        from scripts.quality import flag_segments, render_transcripts
        candidate = row(text='Mataram salah', avg_logprob=-2, review_text='mataram kuwi ngono', review_resolved=True)
        flagged = flag_segments([candidate], 2)
        self.assertEqual(flagged[0]['flags'], [])
        rendered = render_transcripts(flagged)
        self.assertEqual(rendered['raw_transcript'], 'Mataram salah')
        self.assertEqual(rendered['formatted_transcript'], 'Mataram kuwi ngono.')
        self.assertNotIn('kurang jelas', rendered['subtitles'])
        self.assertEqual(rendered['uncertain_segments'], '')
        # Renderer also respects explicit approval of already-flagged stored rows.
        self.assertEqual(render_transcripts([candidate | {'flags': ['low_avg_logprob']}])['uncertain_segments'], '')
        for resolved in [False, 'true', 1, None]:
            with self.subTest(resolved=resolved):
                unconfirmed = candidate | {'review_resolved': resolved}
                result = render_transcripts(flag_segments([unconfirmed], 2))
                self.assertIn('[kurang jelas: Mataram salah]', result['formatted_transcript'])
                self.assertIn('mataram kuwi ngono', result['uncertain_segments'])
                self.assertNotIn('Mataram kuwi ngono.', result['formatted_transcript'])
        missing_text = row(avg_logprob=-2, review_resolved=True)
        self.assertIn('low_avg_logprob', flag_segments([missing_text], 2)[0]['flags'])

    def test_contiguous_phrase_loops_are_flagged_without_marking_normal_repetition(self):
        from scripts.quality import flag_segments
        rows = [{'id': 0, 'start': 0, 'end': 10, 'text': 'Mau cek, mau cek, mau cek, mau cek.'},
                {'id': 1, 'start': 10, 'end': 12, 'text': 'Iya iya, lanjut saja.'}]
        result = flag_segments(rows, 12)
        self.assertIn('repeated_phrase', result[0]['flags'])
        self.assertNotIn('repeated_phrase', result[1]['flags'])


if __name__ == '__main__':
    unittest.main()
