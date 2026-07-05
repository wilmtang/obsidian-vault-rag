# JWT Authentication

A JSON Web Token (JWT) is a signed, base64url-encoded token with three dot-separated
parts: header, payload, and signature. The payload holds claims such as `sub`, `exp`,
and `iat`. Clients send it in the `Authorization: Bearer <token>` header.

The signature is what makes it tamper-evident. With the `HS256` algorithm the server
signs and verifies with a single shared secret; with `RS256` it signs with a private
key and anyone can verify with the public key. Never trust a token whose `alg` header
is `none`.

Because a JWT is self-contained, it cannot be revoked before its `exp` expiry without
extra server-side state — the usual reason to keep access-token lifetimes short.
