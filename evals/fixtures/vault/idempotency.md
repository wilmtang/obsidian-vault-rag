# Idempotency

An idempotent operation yields the identical outcome whether it runs once or many
over. Because repeating it changes nothing beyond the first application, a caller can
safely resend one after a network timeout without fear of a duplicate side effect —
no double charge, no second shipment.

The common technique is a client-supplied key attached to each mutating call. The
server records the key with the result of the first execution; a later call carrying
the same key returns that stored result rather than performing the work twice.

`PUT` and `DELETE` are defined to behave this way; `POST` generally is not, which is
why payment and order endpoints add an explicit key to make retries harmless.
