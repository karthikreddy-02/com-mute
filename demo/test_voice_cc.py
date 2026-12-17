"""Check the caption stream without any model files or audio devices."""
from concurrent.futures import Future
from unittest.mock import patch
import unittest

import numpy as np

from compare import BLOCK
import voice_cc


class CaptionsTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.ones(BLOCK, 'f')
        self.cc = voice_cc.VoiceCaptions(None)
        self.addCleanup(self.cc.pool.shutdown)

    def test_silence_and_short_blips_do_not_request_captions(self):
        for i in range(150):
            self.cc.update(1, self.frame, 40 <= i < 46)
        self.assertIsNone(self.cc.pending)
        self.assertEqual(len(self.cc.lead), 4)

    def test_ignore_non_speech_and_stop_runaway_repetitions(self):
        self.assertEqual(voice_cc.caption_text('[BLANK_AUDIO]'), '')
        phrase = 'He could arrange that satisfactorily.'
        self.assertEqual(voice_cc.caption_text((phrase + ' ') * 6), phrase)
        self.assertEqual(voice_cc.caption_text('Yes, yes, yes!'), 'Yes, yes, yes!')

    def test_disable_or_swipe_discards_late_words(self):
        for epoch in (0, 2):
            self.cc.epoch = self.cc.submitted = 1
            self.cc.pending = Future()
            self.cc.pending.set_result('Previous Short')
            self.assertIsNone(self.cc.update(epoch, self.frame, False))

    def test_busy_recognizer_does_not_build_a_backlog(self):
        self.cc.epoch = self.cc.submitted = 1
        self.cc.pending = pending = Future()
        for i in range(200):
            self.cc.update(1, self.frame, True)
        self.assertIs(self.cc.pending, pending)
        self.assertEqual(self.cc.frames, [])
        pending.set_result('Correct voice')
        self.assertEqual(self.cc.update(1, self.frame, False), 'Correct voice')
        self.assertIsNone(self.cc.update(1, self.frame, False))

    @patch('voice_cc.transcribe', return_value='Match')
    def test_phrase_identity_check_precedes_transcription(self, transcribe):
        class Processor:
            target = np.array([1.0])

            def identity(self, samples):
                return self.match

        processor = self.cc.processor = Processor()
        processor.models = processor
        processor.match = np.array([0.1])
        self.assertFalse(self.cc.recognize([self.frame]))
        transcribe.assert_not_called()
        processor.match = np.array([0.8])
        self.assertEqual(self.cc.recognize([self.frame]), 'Match')
        transcribe.assert_called_once()
