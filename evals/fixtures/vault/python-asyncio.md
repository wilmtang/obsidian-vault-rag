# Python asyncio

`asyncio` runs concurrent code on a single thread using an **event loop**. A
coroutine defined with `async def` suspends at each `await`, handing control back to
the loop so other tasks can run while it waits on I/O.

Concurrency here is cooperative, not parallel: a CPU-bound loop that never awaits
will block everything. `asyncio.gather` runs many coroutines and collects their
results, while `asyncio.create_task` schedules one to run in the background.

Because there is no preemption, you never need locks around ordinary code between
awaits — but any blocking call (a synchronous socket, `time.sleep`) stalls the whole
loop and must be pushed to a thread pool with `run_in_executor`.
