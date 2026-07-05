# Go Goroutines

A goroutine is a lightweight thread managed by the Go runtime. Starting one with the
`go` keyword costs a few kilobytes of stack, so a program can run hundreds of
thousands of them. The runtime multiplexes goroutines onto a small pool of OS
threads.

Goroutines communicate over **channels** rather than shared memory: "share memory by
communicating." A send blocks until a receiver is ready (for an unbuffered channel),
which provides synchronization for free. `select` waits on several channel
operations at once.

Unlike single-threaded cooperative concurrency, goroutines can run in true parallel
across cores, so shared state still needs a mutex or a channel to stay race-free.
