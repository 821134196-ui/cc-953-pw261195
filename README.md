# Index migration when a rule change merges old keys

This is a small, from-scratch migrator for the case where the application's
ordering rule changes and two previously distinct keys become equal. It is a
run-of-the-mill problem with an unusual failure mode: the migration can succeed
completely while the data is wrong, because the wrongness is a *picked value*
rather than an error.

```
indexmig/
  rules.py      ordering rules; key() groups, order() sorts
  catalog.py    SQLite state: records, write-ahead trail, bundles/stage, generations, decisions
  engine.py     state machine, both migration paths, reads that refuse ambiguity
tests/          47 tests across both paths, recovery, and read semantics
demo.py         runs both paths on the same colliding data and narrates the failures
```

## The contract that shapes everything

`new_key = rule.key(record)` may return the same value for several records.
That collapses an ordered map into an ordered *multimap*. The migrator's one
non-negotiable rule is:

> A collision is either decided explicitly or it raises. It is never resolved
> by picking, averaging, or overwriting.

Concretely, `lookup()` and `range()` (strict mode) raise `CollisionError` over a
merged group; `switch()` refuses to publish one unless the caller explicitly
defers it; a write to a key that an explicit decision dropped raises instead of
reviving it; a decision made before the switch is invalidated
(`StaleResolution`) if a concurrent write touches its group. There is no code
path that returns `records["Apples"]` when asked for `"apples"`.

## Path A — freeze, copy once, switch once

```
freeze_copy()   # writes now raise WritesFrozen
run_copy()      # scan records -> copy bundle
switch()        # assert trail == freeze mark, build generation 1
```

**Why it is safe.** The freeze is a *checked* precondition, not an assumption.
`switch()` compares the write trail's head with the bundle's freeze mark and
raises `WritesFrozen` if anything moved. Since nothing was accepted during the
scan, the catch-up delta is provably empty, so there is no merge logic to get
wrong and no window in which two writes can race for one key.

**When to use it.** When a brief stop-write window is acceptable, or when the
application cannot tolerate an ambiguous read at all. The cost is availability,
and the failure mode if the freeze is not actually exclusive is a loud refusal,
not a lost write.

**Collisions.** Detected from the completed copy. With `on_unresolved="raise"`
(the default) the switch does not publish; the operator calls
`resolve(new_key, keep_old, reason)`, and the switch then materialises exactly
the survivor. The decision records the versions it saw, so the freeze path can
never apply it to changed data — data cannot change once frozen.

## Path B — keep writing, decide conflicts later

```
start_pointwise()  # writes keep flowing into generation 0 + the trail
run_pointwise()    # scan fills a bundle, cursor persisted per chunk
switch()           # apply unreflected trail suffix as a catch-up delta
```

**Why it is safe.** Every accepted write gets a monotonically increasing
`version` and is appended to a write-ahead trail under the same writer lock
that applies it. The scan stages a row only if the record still has that exact
version (`stage_put_if_current`), so a scan that read a stale record cannot
overwrite or resurrect a newer one. At switch, under the writer lock, the
unreflected suffix of the trail is applied newest-per-key-wins; deletes remove
rows at or below their version. Every accepted write therefore lands exactly
once: either the scan staged it, or the delta applies it, never both with a
disagreement.

**The honest race.** Because writes keep arriving, a group decision made before
the switch can be wrong by the time the switch runs: a new member may appear, or
a losing member may be rewritten. Rather than apply a stale decision, the
switch raises `StaleResolution`. This is the price of the overlap path and the
reason it is not automatically better than Path A.

**When to use it.** When the stop-write window is unacceptable, and when the
application can tolerate `CollisionError` on reads over ambiguous groups until
someone adjudicates. `switch(on_unresolved="keep_all")` materialises every row;
`lookup`/`range` then raise over the group, and `adjudicate(new_key, keep_old,
reason)` records the explicit winner. Deferral is tracked as *deferred*, never
counted as resolved.

## Range queries over merged groups

`range(low, high)` uses the accepting rule's `order()` on both bounds and on
every key, inclusive. If any new key in the interval carries more than one old
key, strict mode raises with the offending key and all its members. The
alternative — returning both rows — invites a caller to treat the result as a
map and silently read one of them. `mode="records"` is the explicit opt-in for
scanning records; it tags merged rows `merged=True` so the ambiguity travels
with the data.

## Duplicate-key writes

| Situation | Behaviour |
| --- | --- |
| Collision unresolved at `switch()` | `CollisionError`; nothing published |
| Collision deferred (`keep_all`) | both rows indexed; reads raise until `adjudicate` |
| Write to a key dropped by `keep_one` | `CollisionError`; the dropped value is not revived |
| Write after switch creates a *new* merge | write succeeds, row is tagged merged, subsequent reads raise |
| Decision made, then a member is rewritten | `StaleResolution`; the write is not discarded |
| Freeze path, any write during copy | `WritesFrozen` |

## Rollback, crash recovery, verification

* **Rollback** returns acceptance to the previous generation. It is a pin flip,
  not a restore: every write since the switch was applied to *both* generations
  under their own rules, so the old index is already current. The abandoned
  generation's index, rules, and decisions are dropped so a later attempt cannot
  blend stale rows into a fresh index.
* **Recovery** is idempotent. The scan cursor and bundle mark are persisted, so
  a restart resumes. `recover()` re-stages the newest unreflected write per key
  for a lost pointwise bundle. The design deliberately keeps the trail as the
  source of truth rather than relying on in-memory bookkeeping surviving a
  crash.
* **Verification** compares an index generation against the record store and
  the rule, reporting `missing`, `unexpected`, `wrong_version`,
  `intentionally_dropped`, and merged groups separately. `switch()` itself
  refuses to publish (`Incomplete`) if a live record would be unrepresented —
  a hole is a lookup miss indistinguishable from a deletion, so it must fail
  before publication.

## Deliberate limitations

* Keys are strings; rules are pure functions, no locale or ICU collation.
* One process writes at a time (a re-entrant writer lock plus SQLite WAL). The
  trail's `reflected_in IS NULL` claim guard still makes delta claiming
  correct if more than one actor ever scans.
* Bundle scans are ordered by old key and persisted per chunk; this is a
  demonstration-scale design, not a distributed backfill.
* `finalise()` keeps collision decisions. Clearing them would let a dropped key
  be revived after the migration appeared complete.
