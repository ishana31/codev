# TaskFlow Quota Policy Specification

## Overview

`is_within_quota(current_usage, plan_limit)` enforces strict hard caps per plan tier:

- Requests are permitted when `current_usage <= plan_limit`.
- Negative `plan_limit` values raise `ValueError`.
