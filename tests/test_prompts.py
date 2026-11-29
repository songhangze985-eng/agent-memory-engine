from agentmem_core.llm import MockLLMClient, loads_json_object
from agentmem_core.prompts import load_prompt, prompt_dir, render_prompt


def test_prompt_dir_resolves_spec_files():
    directory = prompt_dir()
    assert (directory / "system2_reasoner.txt").is_file()
    assert not (directory / "notebook_layout.txt").exists()


def test_prompt_files_keep_the_spec_contract():
    reason = load_prompt("reason")
    assert "慢系统综合推理与作答器" in reason
    assert "只读隔离" in reason
    assert "{retrieved_top_k_memories}" in reason
    assert "{user_question}" in reason


def test_mock_client_fills_reason_contract():
    client = MockLLMClient()
    outer = [
        {
            "id": "l1",
            "text": "老周对苯甲酸钠过敏",
            "zkeys": ["人物:老周", "禁忌:苯甲酸钠"],
            "attribute": "过敏",
            "value": "苯甲酸钠",
            "revision": 0,
            "historical": False,
            "zone": "OUTER_ANTI_INTUITIVE",
        }
    ]
    reason = render_prompt(
        "reason",
        query_type="FACTUAL",
        retrieved_top_k_memories=outer,
        user_question='"老周对哪种防腐剂过敏？"',
    )
    reason_data = loads_json_object(client.complete(reason))
    assert "苯甲酸钠" in reason_data["final_answer"]
    assert "write_operations" not in reason_data
    assert set(reason_data) == {"evidence_synthesis", "anti_intuitive_override", "rejected_noise_ids", "final_answer"}
