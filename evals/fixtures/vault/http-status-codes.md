# HTTP Status Codes

A `429 Too Many Requests` response means the client has been rate limited. A
well-behaved client reads the `Retry-After` header — a number of seconds or an HTTP
date — and waits that long before trying again instead of hammering the server.

`503 Service Unavailable` signals the server is temporarily overloaded or down for
maintenance; it too may carry `Retry-After`. Distinguish these from `404 Not Found`
(the resource does not exist) and `401 Unauthorized` (missing or bad credentials).

The `5xx` family is the server's fault and is usually worth retrying; the `4xx`
family is the request's fault and usually is not, `429` being the notable exception.
