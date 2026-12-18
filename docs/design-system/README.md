# UCC Hackathon · Design system

Visual proposal for the Pulse Bank fraud analytics dashboard. All payments in this example are synthetic. The colours and fonts are prototype choices and have not been verified against internal UBS brand specifications.

## Design guide

![Palette, typography, icon strokes, tables and chart conventions](guide.png)

## Fraud analytics

![Rule and anomaly model comparison](analytics.png)

Open [UCC-Design.html](UCC-Design.html) locally in a browser to switch models, sort the sample payments and export the displayed rows. The preview uses a fixed snapshot and works offline. Overlap measures agreement between methods. Confirmed outcomes are needed to measure accuracy.

[UCC.css](UCC.css) contains the standalone styles. Scope global selectors before using them in the live dashboard. The HTML embeds the same stylesheet for offline use.
