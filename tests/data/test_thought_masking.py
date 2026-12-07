# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from llamafactory.data.template import TEMPLATES


class CharTokenizer:
    r"""Reversible tokenizer whose token ids are code points."""

    pad_token_id = ord(" ")
    eos_token_id = ord("~")
    bos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:  # like the padding token of a real tokenizer
            token_ids = [token_id for token_id in token_ids if token_id != self.pad_token_id]

        return "".join(chr(token_id) for token_id in token_ids)

    def batch_decode(self, batch_token_ids, skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(token_ids, skip_special_tokens=skip_special_tokens) for token_ids in batch_token_ids]


def _ids(text: str) -> list[int]:
    return [ord(char) for char in text]


def _pad(token_ids: list[int], length: int) -> list[int]:
    return list(token_ids) + [CharTokenizer.pad_token_id] * (length - len(token_ids))


def _spark_template():
    return deepcopy(TEMPLATES["spark"])


def test_remove_thought_ids_block():
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open, thought_close = template.thought_words
    token_ids = _ids("prefix" + thought_open + "reasoning" + thought_close + "answer")
    assert template.remove_thought_ids(tokenizer, token_ids) == _ids("prefixanswer")


def test_remove_thought_ids_closing_marker_only():
    r"""Reasoning templates prefill the opening marker in the prompt."""
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_close = template.thought_words[1]
    token_ids = _ids("reasoning" + thought_close + "answer")
    assert template.remove_thought_ids(tokenizer, token_ids) == _ids("answer")


def test_remove_thought_ids_without_thought():
    template = _spark_template()
    tokenizer = CharTokenizer()
    token_ids = _ids("just an answer")
    assert template.remove_thought_ids(tokenizer, token_ids) == token_ids


def test_remove_thought_ids_multiple_blocks():
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open, thought_close = template.thought_words
    token_ids = _ids(
        thought_open + "first" + thought_close + "middle" + thought_open + "second" + thought_close + "answer"
    )
    assert template.remove_thought_ids(tokenizer, token_ids) == _ids("middleanswer")


def test_remove_thought_ids_unterminated_block():
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open = template.thought_words[0]
    token_ids = _ids("context" + thought_open + "still thinking")
    assert template.remove_thought_ids(tokenizer, token_ids) == _ids("context")


def test_remove_thought_ids_multitoken_markers():
    r"""Markers may be encoded as several tokens, e.g. the Qwen templates."""
    template = deepcopy(TEMPLATES["qwen3"])
    tokenizer = CharTokenizer()
    thought_open, thought_close = template.thought_words
    assert len(_ids(thought_open)) > 1 and len(_ids(thought_close)) > 1
    token_ids = _ids(thought_open + "reasoning" + thought_close + "answer")
    assert template.remove_thought_ids(tokenizer, token_ids) == _ids("answer")


def test_decode_without_thought():
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open, thought_close = template.thought_words
    token_ids = _ids(thought_open + "reasoning" + thought_close + "answer")
    assert template.decode_without_thought(tokenizer, token_ids) == "answer"


def _fake_metric_dependencies(monkeypatch):
    import llamafactory.train.sft.metric as metric_module

    if not hasattr(metric_module, "sentence_bleu"):
        pytest.skip("nltk is required to compute BLEU.")

    monkeypatch.setattr(metric_module, "jieba", SimpleNamespace(cut=lambda text: list(text)), raising=False)

    class FakeRouge:
        def get_scores(self, hypothesis: str, reference: str) -> list[dict]:
            return [{"rouge-1": {"f": 1.0}, "rouge-2": {"f": 1.0}, "rouge-l": {"f": 1.0}}]

    monkeypatch.setattr(metric_module, "Rouge", FakeRouge, raising=False)
    return metric_module


def test_compute_similarity_hides_thought(monkeypatch):
    metric_module = _fake_metric_dependencies(monkeypatch)
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open, thought_close = template.thought_words
    pred_ids = _ids(thought_open + "long reasoning that should not be graded" + thought_close + "answer")
    label_ids = _ids("answer")
    length = max(len(pred_ids), len(label_ids))
    eval_preds = SimpleNamespace(
        predictions=np.array([_pad(pred_ids, length)]), label_ids=np.array([_pad(label_ids, length)])
    )

    hidden = metric_module.ComputeSimilarity(tokenizer=tokenizer, template=template, remove_thought=True)
    assert hidden(eval_preds) == {"rouge-1": 100.0, "rouge-2": 100.0, "rouge-l": 100.0, "bleu-4": 100.0}

    kept = metric_module.ComputeSimilarity(tokenizer=tokenizer, template=template)
    assert kept(eval_preds)["bleu-4"] < 100.0


def test_compute_similarity_handles_empty_prediction(monkeypatch):
    metric_module = _fake_metric_dependencies(monkeypatch)
    template = _spark_template()
    tokenizer = CharTokenizer()
    thought_open = template.thought_words[0]
    pred_ids = _ids(thought_open + "unterminated reasoning")  # no answer at all
    label_ids = _ids("answer")
    length = max(len(pred_ids), len(label_ids))
    eval_preds = SimpleNamespace(
        predictions=np.array([_pad(pred_ids, length)]), label_ids=np.array([_pad(label_ids, length)])
    )
    metrics = metric_module.ComputeSimilarity(tokenizer=tokenizer, template=template, remove_thought=True)(eval_preds)
    assert metrics["bleu-4"] == 0.0


def test_hide_thought_flag_defaults_to_false():
    from llamafactory.hparams import DataArguments

    assert DataArguments(template="spark").hide_thought_in_eval is False
