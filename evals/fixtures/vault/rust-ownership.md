# Rust Ownership

Every value in Rust has a single **owner**. When the owner goes out of scope the
value is dropped and its memory freed — no garbage collector, no manual `free`.
Assigning or passing a non-`Copy` value *moves* ownership, and the original binding
becomes invalid.

The **borrow checker** enforces references at compile time: you may have any number
of immutable borrows (`&T`) or exactly one mutable borrow (`&mut T`), but never
both at once. This rule is what statically rules out data races and use-after-free.

Lifetimes annotate how long a reference stays valid so the compiler can prove a
borrow never outlives the data it points to.
