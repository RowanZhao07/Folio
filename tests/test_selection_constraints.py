"""The small-model grammar constrains syntax, never forces evidence selection."""
import json
import threading

import pytest

from src.llm import SelectionConstraint, TransformersLLM, selection_json_prefix


class AsciiTokenizer:
    eos_token_id = 0
    all_special_ids = [0, 16]
    pieces = {0: '<eos>', 1: '[', 2: ']', 3: ',', 4: '1', 5: '2', 6: '3',
              7: '10', 8: '0', 9: '11', 10: '[1', 11: ',2', 12: '[99]',
              13: '1,2]', 14: '\n', 15: 'yes', 16: '<think>', 17: '01',
              18: '９', 19: '12', 20: ' ', 21: '99', 22: '9', 23: '20'}

    def get_vocab(self):
        return {text: token for token, text in self.pieces.items()}

    def decode(self, tokens, **kwargs):
        return ''.join(self.pieces[token] for token in tokens)


def allowed(constraint, *tokens):
    # Prompt IDs are deliberately absent from the fake vocabulary; the callback
    # must only decode tokens generated after the input prompt.
    return constraint(0, [1001, 1002, *tokens])


@pytest.mark.parametrize('text', ['', '[', '[]', '[1', '[1]', '[1,', '[1,1', '[1,10]', '[12,2]'])
def test_valid_prefixes_include_empty_and_multidigit_choices(text):
    assert selection_json_prefix(text, 12)


@pytest.mark.parametrize('text', ['answer: [1]', '[0]', '[01]', '[13]', '[1,1]', '[1,]',
                                 '[,1]', '[[1]]', '[1]2', '[1][2]', '[９]', '[ 1]',
                                 '[1,2,1]', '[1,1,2]', '[-1]', '[1.0]', '[true]', '[999'])
def test_invalid_or_out_of_range_arrays_are_never_accepted(text):
    assert not selection_json_prefix(text, 12)


def test_empty_array_is_a_real_early_choice_and_eos_only_follows_completion():
    rule = SelectionConstraint(AsciiTokenizer(), 12, 2)
    assert 0 not in allowed(rule)
    assert 2 in allowed(rule, 1)  # '[' -> ']' permits rejection before any ID.
    assert allowed(rule, 1, 2) == [0]
    assert 0 not in allowed(rule, 1, 4)  # '[1' still needs a closing bracket.
    assert allowed(rule, 10, 2) == [0]
    assert not {12, 14, 15, 16, 17, 18, 20}.intersection(allowed(rule))


def test_repeated_number_prefix_can_extend_but_cannot_close_as_duplicate():
    rule = SelectionConstraint(AsciiTokenizer(), 12, 2)
    assert 8 in allowed(rule, 1, 4, 3, 4)  # [1,1 -> [1,10
    assert 2 not in allowed(rule, 1, 4, 3, 4)  # [1,1] would repeat ID 1.
    assert 2 in allowed(rule, 1, 4, 3, 4, 8)
    assert allowed(rule, 1, 4, 3, 4, 8, 2) == [0]


def test_zero_candidates_only_allows_an_empty_array():
    rule = SelectionConstraint(AsciiTokenizer(), 0, 2)
    assert allowed(rule) == [1]
    assert allowed(rule, 1) == [2]
    assert allowed(rule, 1, 2) == [0]


def test_maximum_eight_items_cannot_be_extended_with_a_ninth():
    assert selection_json_prefix('[1,2,3,4,5,6,7,8]', 12)
    assert not selection_json_prefix('[1,2,3,4,5,6,7,8,', 12)
    assert not selection_json_prefix('[1,2,3,4,5,6,7,8,9]', 12)
    assert selection_json_prefix('[1,2]', 12, max_items=2)
    assert not selection_json_prefix('[1,2,', 12, max_items=2)


def test_all_reachable_small_grammar_outputs_are_unique_valid_arrays():
    tokenizer = AsciiTokenizer()
    rule = SelectionConstraint(tokenizer, 3, 2, max_items=2)
    pending = [()]
    visited, completed = set(), set()
    while pending:
        prefix = pending.pop()
        if prefix in visited:
            continue
        visited.add(prefix)
        assert len(prefix) <= 8, 'grammar must not allow unbounded whitespace or prose'
        choices = allowed(rule, *prefix)
        assert choices
        if tokenizer.eos_token_id in choices:
            assert choices == [tokenizer.eos_token_id]
            text = tokenizer.decode(prefix)
            selected = json.loads(text)
            assert len(selected) <= 2 and len(selected) == len(set(selected))
            assert all(type(n) is int and 1 <= n <= 3 for n in selected)
            completed.add(tuple(selected))
        else:
            pending.extend(prefix + (token,) for token in choices)
    assert completed == {(), (1,), (2,), (3,), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)}


def test_constraint_checks_full_decode_not_just_single_token_text():
    class ContextDependentTokenizer(AsciiTokenizer):
        def decode(self, tokens, **kwargs):
            text = super().decode(tokens, **kwargs)
            return '[99' if list(tokens) == [1, 4] else text
    rule = SelectionConstraint(ContextDependentTokenizer(), 3, 2)
    assert 4 not in allowed(rule, 1)
    assert 5 in allowed(rule, 1)


@pytest.mark.parametrize('model_path,constrained', [('models/MiniMind2', True), ('Qwen/Qwen2.5-1.5B-Instruct', False)])
def test_selector_only_constrains_minimind_and_never_retries_a_valid_empty_choice(model_path, constrained):
    class Model(TransformersLLM):
        def __init__(self):
            self.model_path = model_path
            self.calls = []

        def _stream(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            yield '[]'

    model = Model()
    units = [dict(id=i, text=f'evidence {i}') for i in range(1, 13)]
    selected, metrics = model.select('unsupported question', units)
    assert selected == [] and len(model.calls) == 1 and metrics['selection_attempts'] == 1
    options = model.calls[0][1]
    if constrained:
        assert options['selection_count'] == 12
        assert options['max_new_tokens'] == 27
    else:
        assert 'selection_count' not in options
        assert options['max_new_tokens'] == 128


def test_cancelled_selector_does_not_publish_a_forced_selection():
    stop = threading.Event()

    class Model(TransformersLLM):
        model_path = 'models/MiniMind2'

        def __init__(self):
            pass

        def _stream(self, *args, **kwargs):
            stop.set()
            yield '['

    published = []
    result, _ = Model().select('test', [dict(id=1, text='fact')], stop, published.append)
    assert result == [] and not published
