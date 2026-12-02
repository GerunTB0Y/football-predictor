# Club logos and player photos

The app draws its own club badges (a shield in club colours) and player
avatars (initials in club colours). To show real images instead, put them in
these folders. The app picks them up automatically; you don't need to change
any code.

| Folder | What goes in it | Example |
|---|---|---|
| `assets/logos/` | One logo per club | `manchester-city.png` |
| `assets/players/` | One head-and-shoulders photo per player | `erling-haaland.png` |

**File names** are the club or player name in lower case, with accents removed
and spaces replaced by `-`. `Martin Ødegaard` → `martin-odegaard.png`.
[`FILENAMES.md`](FILENAMES.md) lists the exact name for every club and player in the current squads.

**Formats:** `.png`, `.jpg`, `.jpeg`, `.webp` or `.svg`. Square images work
best for photos. Keep each file small (under ~100 KB) so the app stays fast.

Any club or player without an image keeps the drawn badge or avatar.

## Only use images you have the rights to

Club crests are registered trademarks and player photos are copyrighted.
This repository is public, so only add images you are allowed to publish, for
example ones you licensed from a sports-image provider, ones released under an
open licence that allows reuse, or your own photos. Images copied from club
websites or search results usually are not allowed.
