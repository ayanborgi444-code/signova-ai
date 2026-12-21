# SIGNOVA AI Firestore Security Specification

## 1. Data Invariants
1. **Zero PII Exposure**: None of `gestures`, `samples`, `models`, `models/{modelId}/chunks`, or `settings` store email addresses, phone numbers, addresses, credentials, or user profiles.
2. **Shared Read, Verified Write**: Published library items (`isPublic == true`) can be read by visitors opening a shared app link so collected samples and trained models work immediately on refresh, deploy, or sharing. All writes (`create`, `update`, `delete`) require a verified signed-in Google account (`request.auth != null && request.auth.token.email_verified == true`).
3. **Owner & Admin Immutability**: On `create`, `ownerId` MUST equal `request.auth.uid` and `createdAt`/`updatedAt` MUST equal `request.time`. On `update`, `ownerId` and `createdAt` are immutable, and only the owner or a verified admin (`ayanborgi444@gmail.com` with `email_verified == true` or listed in `/admins/{uid}`) may mutate or delete documents.
4. **Master Gate on Model Chunks**: Every `/models/{modelId}/chunks/{chunkId}` document MUST reference an existing parent `/models/{modelId}` document (`exists()` / `get()`), match `incoming().modelId == modelId`, and match the parent's `ownerId` (or admin) on writes.
5. **Strict Size & Type Bounds**: Every string and list has explicit `.size()` limits to prevent document exhaustion and Denial-of-Wallet attacks. Document IDs are validated against `^[a-zA-Z0-9_\-]+$` (<= 128 chars).
6. **No Client Self-Assigned Roles**: `/admins/{uid}` is strictly write-denied (`allow write: if false`).

## 2. The "Dirty Dozen" Adversarial Payloads
1. **Unauthenticated Create**: Create `/gestures/hello` with `request.auth == null` -> `PERMISSION_DENIED`.
2. **Unverified Admin Email Spoof**: Create/delete `/samples/s1` with `email: "ayanborgi444@gmail.com"` and `email_verified: false` -> `PERMISSION_DENIED`.
3. **Owner Spoofing**: Signed-in user `uid_a` creates `/samples/s2` with `ownerId: "uid_b"` -> `PERMISSION_DENIED`.
4. **Shadow Field Injection**: Signed-in user creates `/gestures/g1` with extra field `isAdmin: true` -> `PERMISSION_DENIED`.
5. **Cross-Owner Delete**: Signed-in user `uid_b` deletes `/samples/s1` owned by `uid_a` -> `PERMISSION_DENIED`.
6. **Poisoned Document ID**: Read or write `/gestures/` with a 500-char ID or invalid characters (`../hack`) -> `PERMISSION_DENIED`.
7. **Timestamp Forgery**: Create `/models/m1` with client-provided `createdAt: 2020-01-01T00:00:00Z` instead of `request.time` -> `PERMISSION_DENIED`.
8. **Immutable Field Overwrite**: Owner updates `/models/m1` changing `version` or `ownerId` -> `PERMISSION_DENIED`.
9. **Value Poisoning on Update**: Owner updates `/settings/s1` setting `value` to a 5,000-character string or boolean -> `PERMISSION_DENIED`.
10. **Orphaned Model Chunk**: Create `/models/nonexistent/chunks/chunk_0` when parent `/models/nonexistent` does not exist -> `PERMISSION_DENIED`.
11. **Oversized Sample Payload**: Create `/samples/big` with `encodedLandmarks` > 200,000 chars or `frameCount: 9999` -> `PERMISSION_DENIED`.
12. **Self-Assigned Admin**: Signed-in user writes `/admins/{uid}` with `{ role: "admin" }` -> `PERMISSION_DENIED`.
