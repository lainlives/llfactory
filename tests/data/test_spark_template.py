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

import os
from copy import deepcopy

import pytest

from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.data.template import TEMPLATES, SparkReasoningTemplate
from llamafactory.extras.constants import DEFAULT_TEMPLATE, SUPPORTED_MODELS, DownloadSource
from llamafactory.hparams import DataArguments
from llamafactory.model.model_utils.rope import patch_transformers_rope_parameters
from llamafactory.webui.common import get_template


SPARK_MODEL = os.getenv("SPARK_MODEL", "Spark-X2.6")

SOS = "<" + chr(0xFF5C) + "start" + chr(0x2581) + "of" + chr(0x2581) + "sentence" + chr(0xFF5C) + ">"
EOS = "<" + chr(0xFF5C) + "end" + chr(0x2581) + "of" + chr(0x2581) + "sentence" + chr(0xFF5C) + ">"
SYSTEM_OPEN, SYSTEM_CLOSE = "<|", "System|>"
USER_OPEN, USER_CLOSE = "<|", "User|>"
BOT_OPEN, BOT_CLOSE = "<|", "Bot|>"
TOOL_OPEN, TOOL_CLOSE = "<|", "Tool|>"
THINK_OPEN = "<" + "think" + ">"  # opening tag of a thinking block
THINK_CLOSE = "<" + "/think" + ">"  # closing tag of a thinking block

THINKING_INSTRUCTION = (
    "\n`thinking_effort` guides on how much to think in your thinking channel (not including the "
    "response channel), supported values include `low` and `high`."
    "\nNow the system is invoked with `thinking_effort=high`."
)

MESSAGES = [
    {"role": "user", "content": "How are you"},
    {"role": "assistant", "content": "I am fine!"},
]


class CharTokenizer:
    r"""Minimal reversible tokenizer for testing rendered template text."""

    eos_token_id = ord("~")
    bos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


def _render_oneturn(template: "SparkReasoningTemplate", messages: list[dict[str, str]]) -> tuple[str, str]:
    tokenizer = CharTokenizer()
    prompt_ids, answer_ids = template.encode_oneturn(tokenizer, messages)
    return tokenizer.decode(prompt_ids), tokenizer.decode(answer_ids)


def test_spark_registration():
    assert isinstance(TEMPLATES["spark"], SparkReasoningTemplate)
    assert TEMPLATES["spark"].thought_words == (THINK_OPEN, THINK_CLOSE)
    assert TEMPLATES["spark"].default_system == "\nyou are a helpful assistant."


def test_spark_webui_model_info():
    model_path = os.getenv("SPARK_X2_6_MODEL", "Spark-X2.6")
    assert "Spark-X2.6" in SUPPORTED_MODELS
    assert SUPPORTED_MODELS["Spark-X2.6"][DownloadSource.DEFAULT] == model_path
    assert DEFAULT_TEMPLATE["Spark-X2.6"] == "spark"
    assert get_template("Spark-X2.6") == "spark"  # the model dropdown selects the template


def test_spark_empty_thought():
    template = deepcopy(TEMPLATES["spark"])
    assert template.add_thought() == THINK_OPEN  # prompt already ends with it
    assert template.add_thought("reasoning") == THINK_OPEN + "reasoning" + THINK_CLOSE


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_spark_encode_oneturn(enable_thinking: bool):
    template = deepcopy(TEMPLATES["spark"])
    template.enable_thinking = enable_thinking
    prompt_text, answer_text = _render_oneturn(template, MESSAGES)
    if not enable_thinking:  # the prefilled closing tag moves to the prompt, so it receives no loss
        assert prompt_text.endswith(BOT_OPEN + BOT_CLOSE + THINK_OPEN)
        assert answer_text == "I am fine!" + EOS
        return

    system = template.default_system + (THINKING_INSTRUCTION if enable_thinking else "")
    assert prompt_text == (
        SOS
        + SYSTEM_OPEN
        + SYSTEM_CLOSE
        + system
        + EOS
        + SOS
        + USER_OPEN
        + USER_CLOSE
        + "How are you"
        + EOS
        + SOS
        + BOT_OPEN
        + BOT_CLOSE
        + (THINK_OPEN if enable_thinking else "")
    )
    # the target continues the thinking block that the prompt already started
    assert answer_text == "I am fine!" + EOS


def test_spark_custom_system():
    template = deepcopy(TEMPLATES["spark"])
    tokenizer = CharTokenizer()
    prompt_ids, _ = template.encode_oneturn(tokenizer, MESSAGES, system="Be concise.")
    prompt_text = tokenizer.decode(prompt_ids)
    assert prompt_text.startswith(SOS + SYSTEM_OPEN + SYSTEM_CLOSE + "Be concise." + EOS)
    assert "thinking_effort" not in prompt_text  # the instruction belongs to the default system only


def test_spark_encode_multiturn():
    template = deepcopy(TEMPLATES["spark"])
    tokenizer = CharTokenizer()
    encoded_pairs = template.encode_multiturn(tokenizer, MESSAGES * 2, system="Be concise.")

    template.enable_thinking = True
    encoded_pairs = template.encode_multiturn(tokenizer, MESSAGES * 2, system="Be concise.")
    first_prompt = tokenizer.decode(encoded_pairs[0][0])
    second_prompt = tokenizer.decode(encoded_pairs[1][0])
    assert (
        first_prompt
        == SOS
        + SYSTEM_OPEN
        + SYSTEM_CLOSE
        + "Be concise."
        + EOS
        + SOS
        + USER_OPEN
        + USER_CLOSE
        + "How are you"
        + EOS
        + SOS
        + BOT_OPEN
        + BOT_CLOSE
        + THINK_OPEN
    )
    assert (
        second_prompt == SOS + USER_OPEN + USER_CLOSE + "How are you" + EOS + SOS + BOT_OPEN + BOT_CLOSE + THINK_OPEN
    )
    for _, answer_ids in encoded_pairs:
        assert tokenizer.decode(answer_ids) == "I am fine!" + EOS


def test_spark_tool_observation():
    template = deepcopy(TEMPLATES["spark"])
    tokenizer = CharTokenizer()
    messages = [
        {"role": "user", "content": "Weather?"},
        {"role": "function", "content": '{"name": "get_weather", "arguments": {}}'},
        {"role": "observation", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
    encoded_pairs = template.encode_multiturn(tokenizer, messages, system="Be concise.")
    assert len(encoded_pairs) == 2
    assert tokenizer.decode(encoded_pairs[1][0]).endswith(
        SOS + TOOL_OPEN + TOOL_CLOSE + "<tool_response>sunny</tool_response>" + EOS + SOS + "<|" + "Bot|>" + THINK_OPEN
    )


def test_spark_reasoning_effort():
    template = deepcopy(TEMPLATES["spark"])
    template.enable_thinking = True
    template.reasoning_effort = "low"
    assert template._get_reasoning_instruction().endswith("thinking_effort=low`.")
    template.reasoning_effort = "medium"
    with pytest.raises(ValueError):
        template._get_reasoning_instruction()


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.skipif(not os.path.isdir(SPARK_MODEL), reason=f"Spark checkpoint not found at {SPARK_MODEL}")
@pytest.mark.parametrize("enable_thinking", [True, False])
def test_spark_matches_model_chat_template(enable_thinking: bool):
    r"""The conversation is tokenized identically to the chat template of the checkpoint."""
    patch_transformers_rope_parameters()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SPARK_MODEL, trust_remote_code=True)
    template = get_template_and_fix_tokenizer(
        tokenizer, DataArguments(template="spark", enable_thinking=enable_thinking)
    )
    prompt_ids, answer_ids = template.encode_oneturn(tokenizer, MESSAGES)
    expected = tokenizer.apply_chat_template(
        MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    thought_words = template.thought_words
    prompt_text = tokenizer.decode(prompt_ids)
    # the checkpoint renders the system block as '<|System|>' + '\n' + system + eos
    system_block = expected[: expected.index(USER_OPEN + USER_CLOSE)]
    expected_ids = tokenizer.encode(system_block, add_special_tokens=False)
    assert prompt_ids[: len(expected_ids)] == expected_ids
    assert prompt_text[len(system_block) :].startswith(USER_OPEN + USER_CLOSE + "How are you" + EOS)
    if enable_thinking:  # the default system carries the instruction and the prompt prefills the opening tag
        assert "thinking_effort=high`" in prompt_text
        assert prompt_text.endswith(BOT_OPEN + BOT_CLOSE + thought_words[0])
        expected_suffix = BOT_OPEN + BOT_CLOSE + thought_words[0]
    else:
        assert "thinking_effort" not in prompt_text
        assert prompt_text.endswith(BOT_OPEN + BOT_CLOSE + THINK_OPEN)  # prefilled by the template itself
        expected_suffix = BOT_OPEN + BOT_CLOSE + thought_words[1]
    # the last bot turn of the checkpoint's generation prompt is rendered exactly as the template renders it
    assert expected.endswith(expected_suffix)
    assert tokenizer.decode(answer_ids).startswith("I am fine!")
