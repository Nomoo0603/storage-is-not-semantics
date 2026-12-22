| bug | X-on (5 tests, on-policy) | X-off (5 tests, on + one off-policy point) |
|---|---|---|
| slime-2457 | **caught** X4 | **caught** X4 |
| transformers-ga | **caught** X1, X4 | **caught** X1, X4 |
| slime-2247 | miss | miss |
| skyrl-1353 | miss | miss |
| skyrl-1507 | **caught** X3, X4 | **caught** X3, X4 |
| prime-2562 | **caught** X2, X4 | **caught** X2, X4 |
| openrlhf-gspo | miss | miss |
| verl-5366 | **caught** X2 (scale), X4 | **caught** X2 (scale), X4 |
| slime-1372 | miss · FP X4 | miss · FP X4 |
| openrlhf-df78645 | **caught** X1, X2, X4 | **caught** X1, X2, X4 |
| skyrl-1296 | **caught** X1, X2, X4 | **caught** X1, X2, X4 |
| verl-5417 | miss | miss |

Detected: X-on 7/12, X-off 7/12. False positives (fail on the post-fix side): X-on ['slime-1372:X4']; X-off ['slime-1372:X4'].
