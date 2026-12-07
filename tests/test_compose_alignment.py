import pytest

from scripts.train_compose_lora import encode_example, spoken_variant
from src.evidence import EvidencePlanner
from src.grounding import anchor_check, parse_draft, render_claims
from src.intent import answer_intent, overview_question


@pytest.mark.parametrize(('question', 'intent'), [
    ('它是干嘛用的？', 'overview'),
    ('咋截屏？', 'procedure'),
    ('防水能到多少米？', 'parameter'),
    ('连不上手机，咋办？', 'troubleshooting'),
    ('用蓝牙连手机，还能开降噪吗？', 'yes_no'),
])
def test_spoken_answer_intent(question, intent):
    assert answer_intent(question) == intent
    assert not overview_question('介绍一下低光模式是干嘛用的')


def test_anchor_checks_each_clause_and_each_citation():
    units = [dict(id=1, text='通过蓝牙连接手机时，内录和降噪功能不可用。', citation=1),
             dict(id=2, text='按下按钮退出菜单。', citation=2)]
    for draft, accepted in [
        ('用蓝牙连上手机时，内录和降噪功能不能用。[1]', True),
        ('通过蓝牙连接手机时，内录和降噪功能不可用。画质随之提升。[1]', False),
        ('通过蓝牙连接手机时，内录和降噪都能用。[1]', False),
        ('通过蓝牙连接手机时，内录和降噪功能不可用。[1][2]', False),
    ]:
        claims, errors = parse_draft(draft, units)
        assert (not errors and not anchor_check(claims, units)) == accepted


def test_scalar_rendering_preserves_decimal_and_parenthesised_part_number():
    u = dict(id=1,text='2.5 毫米，使用部件（2）。',citation=1)
    claims, errors = parse_draft(u['text']+'[1]', [u])
    assert not errors
    assert render_claims(claims,[u])[0].startswith(u['text'])


def test_conditional_question_keeps_only_the_complete_direct_fact():
    units = [dict(id=1, text='开启手机蓝牙功能并配对。', procedure=True),
             dict(id=2, text='蓝牙连接手机时，内录和降噪功能不可用。')]
    result = EvidencePlanner.direct_fact_units('用蓝牙连手机，还能开降噪吗？', units)
    assert len(result) == 1 and result[0]['direct_answer']
    assert result[0]['text'] == units[1]['text']


def test_training_budget_never_truncates_or_masks_the_entire_answer():
    class Tokenizer:
        eos_token_id = 9

        def apply_chat_template(self, *args, **kwargs):
            return 'abc'

        def __call__(self, value, **kwargs):
            return {'input_ids': [1]*len(value)}

    row = {'question':'怎么设置','answer':'答案','units':[]}
    encoded = encode_example(row, Tokenizer(), 6)
    assert encoded['labels'] == [-100, -100, -100, 1, 1, 9]
    assert encode_example(row, Tokenizer(), 5) is None
    assert spoken_variant('路由器怎样关闭 5GHz？请说明手册中的操作和必要条件。') == (
        '我用的是路由器，想问下“关闭 5GHz”具体怎么弄？要先准备什么？')
