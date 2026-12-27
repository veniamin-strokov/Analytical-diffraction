# Code conventions

The goal is code a human can read and support for a long time. A result that works but is hard to read is not done.

## Reduce unnecessary complexity

Code should be no harder to understand than the algorithm it implements. Treat every extra concept, layer, option, helper object or indirection as a cost that needs a reason.

- Prefer removing over adding. Before adding a helper, parameter or class, check whether the existing ones can express it.
- No speculative generality: no options, hooks or abstractions nobody uses yet, unless the user asked for them.
- When reviewing a diff, ask whether a fresh reader would need more effort than the algorithm itself requires. If so, simplify before reporting.
- If you find complexity you didn't introduce, report it instead of silently working around it.

## Read-back check (before reporting any code or tests)

- Read every new name aloud as a phrase. If it sounds wrong or needs explaining, rename it.
- For every function: say in one line what it does. If that needs "and", split it.
- For every test: point to the line that shows the behaviour under test. If you can't, rewrite the test.
- For every line: does it do one step of the algorithm? If not, split it into named steps.

## Samples first

For a new kind of artifact (a test file, a naming scheme, a style rewrite across files), show the user 1–3 samples and get a go before producing the rest.

## Names

- Spell names out. Allowed short forms are the standard physics symbols: `eps`, `mu`, `k`, `n_max`, `theta`, `phi`, `RCS`. Don't invent new ones.
- Test names follow the pattern who + situation + result, for example `test_expired_session_redirects_to_login`. Don't put the expected outcome's label in front, as in `test_redirect_session_expired_login`.

## One step per line

```python
# bad: optional-argument logic folded into a filter
return [item for item in items if limit is None or item.size < limit]

# good
if limit is None:
    return list(items)
small = [item for item in items if item.size < limit]
return small
```

```python
# bad: chain relying on the truthiness of returned objects
return self._try_cache(key) or self._load(key)

# good
value = self._try_cache(key)
if value is None:
    value = self._load(key)
return value
```

```python
# bad: a nested conditional expression inside a generator
labels = [(name, "admin" if user.admin else "owner" if user.id == owner else "guest") for name, user in users]

# good: a named helper with plain ifs
def _label(user, owner):
    if user.admin:
        return "admin"
    if user.id == owner:
        return "owner"
    return "guest"
```

- Don't build a throwaway object just to reuse one of its methods. Extract a function instead.
- No logic in `return` lines: compute into a named local first, then return it.

## Fine as they are (don't "fix")

```python
old, self.state = self.state, new                        # tuple swap
active = [user for user in users if user.active]         # single-step comprehension
```

Don't expand a single-step comprehension into a loop.

## Tests

- Test the public API and the physics (known limits, snapshots of verified results). Ask before adding tests for anything else.
- One test per behaviour. No tests for renames, attribute existence or each parameter separately.
- Test the real classes directly. Don't create a double or wrapper object unless the user agrees.
- Use only committed inputs.
- A test reads like the behaviour: set up, act, assert. Each step is visible in the test body, not hidden in a table of step tuples.
