# Solana Amount Inference Auditor (sia)

An open-source tool that measures how private confidential payments on Solana are in practice.

Solana Privacy Rings (Default Ring) and Token-2022 Confidential Balances hide the **asset and amount** of a private transfer, while deposits, withdrawals and transfer participants stay public. Public flows around a hidden transfer constrain it. `sia` turns those public flows into a graph and solves linear programs that give, for every hidden transfer:

- the **range of amounts** consistent with all public data (min and max), and
- the **set of assets** the transfer could be in.

If the range collapses to a single value, or only one asset is possible, that information is not actually private.

## Status

Research prototype. It indexes and decodes the full mainnet history of the Privacy Rings program and runs the inference model on it. Planned next:

- refining the model and adding probabilistic (not only exact) leakage estimates
- `sia simulate`: a pre-transaction check that wallets can run on a user's **own planned transfer**
- support for Token-2022 Confidential Balances and anonymous Custom Rings

## How it works

1. **Index.** Download every signature and transaction of the Privacy Rings program (`ring1GaLCuJnkUMVkX2JeZLTTX17wKsV4fZmPVzXANW`) through a Solana RPC.
2. **Decode.** Parse program instructions (Deposit, Transact, MergeTransact, PublicWithdraw, …) in the wincode format used by [helius-labs/zolana](https://github.com/helius-labs/zolana), and recover the public legs (SOL and SPL amounts at interface PDAs).
3. **Build the flow graph.** Owners are nodes; deposits, withdrawals and private transfers are time-ordered events.
4. **Solve.** Per connected component and per asset, a balance-chain LP (no balance goes negative, all public flows must be explained) is minimised and maximised for each hidden transfer, using HiGHS.

The model is checked against synthetic cases with known answers, including cases where only the sum of two transfers is determined and the tool must not claim either amount.

## Quick start

Requires Python 3.11+ and an RPC endpoint (a free Helius key is enough).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your key in .env

python -m sia signatures           # resumable
python -m sia transactions         # resumable
python -m sia decode
python -m sia infer --zero-initial # only valid with full history since launch
```

Run the tests:

```bash
python -m pytest -q tests
```

## Data and ethics

- Collected data goes to `data/`, which is git-ignored. Do not publish it.
- Results are meant to be reported **only as aggregates**. Do not publish tables that map addresses to inferred amounts or assets.
- Weaknesses found with this tool should be disclosed privately to the affected protocol (for Privacy Rings: the contact in the program's `security.txt`) before any public report.

## License

Apache License 2.0. See [LICENSE](LICENSE).
