# Assignment 1 — Student Test Explanations

## Test 1: Causal Masking

**Test:** `test_causal_masking`

**Expected behaviour:** Changing the fourth token of an input sequence must not change the model's predictions for the first three positions.

**Bug detected:** This test detects an incorrectly implemented causal attention mask that allows earlier positions to access information from future tokens.

**Limitation:** The test does not establish that the model correctly uses all previous tokens. A model that ignores earlier context could still pass.

## Test 2: Next-Token Alignment

**Test:** `test_next_token_alignment`

**Expected behaviour:** The input sequence `[10, 20, 30, 40, 50]` must produce inputs `[10, 20, 30, 40]` and targets `[20, 30, 40, 50]`. The original token order and tensor device must be preserved.

**Bug detected:** This test detects incorrect target shifting, including accidentally using the current token as the prediction target.

**Limitation:** The test does not check whether the model calculates cross-entropy loss correctly.

### Bug Demonstration

I deliberately changed the target construction from:

```python
y = windows[:, 1:]
```

to:

```python
y = windows[:, :-1]
```

This caused the target sequence to become identical to the input sequence.

The `test_next_token_alignment` test failed because the generated targets did not match the expected next-token values.

After restoring the correct target shift, the same test passed.

**Evidence files:**
- `bug_demo/train_buggy.py`
- `bug_demo/train_fixed.py`
- `bug_demo/bug_fix.diff`
- `bug_demo/failing_test.txt`
- `bug_demo/passing_test.txt`

## Test 3: Parameter Updates

**Test:** `test_parameters_are_updated`

**Expected behaviour:** After one optimizer step, at least one model parameter must change, and both the reported loss and gradient norm must be finite.

**Bug detected:** This test detects a training implementation that fails to update the model parameters.

**Limitation:** The test does not guarantee that the parameter updates are mathematically correct or that gradient clipping is implemented properly. It also does not establish that the loss decreases over repeated steps.