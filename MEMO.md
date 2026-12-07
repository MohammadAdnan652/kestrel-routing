# Memo: replacing the routing bot

**To:** Ritu Deshpande, Head of D2C Operations · **Cc:** Farhan Sheikh, Meenal Joshi, Tanmay Kulkarni
**Re:** Routing bot renewal

### The decision

**Don't renew the bot. Switch to the new router, but not on the test you set.**

You asked for something that matches the old labels 90% of the time. Those labels are the bot's own first guesses, and the resolution log shows **nearly 1 in 4 of them were wrong**: the request was transferred and closed by another team. I built a version that copies the labels 96% of the time. It would also copy those mistakes and save nothing.

So I trained the new router on **where each request was actually resolved**. That is the number that drives Meenal's transfers.

### The number

On the most recent three months (Apr – Jun 2026), which the router never saw while learning:

|  | Sent to the right team first time |
|---|---|
| Today's bot | **77%** |
| New router | **84%** |

Misroutes drop by about **30%**, from roughly 170 to 118 a month.

90% isn't reachable by any router today, and here is why. About **1 in 7 requests just say "please call me about my purifier"** (or similar) without saying what's wrong. These end up spread across all seven teams, and nothing in the request predicts which. The router gets the other 6 in 7 right **95% of the time**. It marks the vague ones **"check on pickup"** so nobody mistakes a guess for an answer.

### The rupees

Each misroute costs about **Rs 700** (1.4 transfers at Rs 305, plus Rs 260 for the extra customer contact; your policy figures).

| Per month | Bot | New router |
|---|---|---|
| Misroute cost | Rs 1,18,000 | Rs 82,000 |
| Licence | Rs 26,700 | **Rs 0** |
| Running cost (Farhan) | n/a | **Rs 0.** Runs on an ordinary computer, no AI charge per request. |

**Saving: about Rs 63,000 a month, or Rs 7.5 lakh a year.** That is more than twice the licence you were planning to cut.

### What to do next week

1. **Give notice on the bot contract** and run the new router alongside it for two weeks. Agents see both suggestions, and Meenal's team records which was right. This confirms the 84% on live traffic before anything is switched off.
2. **Add one question at intake for "call me" requests:** *"What's the problem: not working, installation, filter/spares, return, warranty, payment, or how-to?"* (an IVR menu option or a chat button). It's about 107 requests a month that today are pure guesswork. Asking first should save up to a further **Rs 55,000 a month** in transfers. That is an estimate; the pilot will measure it.
3. **Plan headcount on what teams actually close, not on what the bot sent them.** The bot's view overstates Repairs, Billing and Filters and understates the rest:

| Team (per month, Apr – Jun) | Bot sent | Actually closed |
|---|---|---|
| Repairs | 206 | 166 |
| Returns & Replacement | 84 | 109 |
| Installs & Demo | 77 | 107 |
| Product Advice | 74 | 90 |
| Warranty Claims | 66 | 86 |
| Billing | 110 | 85 |
| Filters & Consumables | 95 | 69 |

4. **Ask Tanmay to fix two data issues at source:** garbled text in old Zoho records, and Zoho resolution times stored in UTC. Until fixed, about 1 in 4 old Zoho requests looks "resolved before it was created", which would distort any turnaround figures you use for headcount.
