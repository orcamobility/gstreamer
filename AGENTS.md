# Agent Guidelines for Coram's GStreamer fork

These guidelines apply to all branches and PRs on `orcamobility/gstreamer`
(including branches based on `main`, which mirrors upstream and does not carry
this file). Do not apply these to any other project, org, or fork.

## Public Repository

`orcamobility/gstreamer` is a public fork of the GStreamer GitHub mirror. Do
not include any customer information, PII, or proprietary Coram data in branch
names, commit messages, PR titles/descriptions, or PR comments/review replies
inside this repo. Examples:

* Names of NVRs, people, customers, organisations, and so on
* Pricing information
* Fleet-wide statistics that may leak deployment counts or Coram market data
* Software versions of any Coram products such as NVRs, ACBs, etc or any
  Coram apps, except GStreamer and its direct dependencies
* Any prod data such as footage, audio, images, etc.
* Device IP addresses (even private subnet IPs) and MAC addresses
* Internal hostnames, container/binary paths, and RTSP URLs or credentials in
  pasted logs or stack traces (`gdb`, `perf`, etc.)

GitHub retains edit history for PR descriptions and comments, and git retains
pushed commits, so scrub all text *before* the first push or PR creation. If
sensitive information is pushed or posted, stop and notify a human to redact
or recreate it.

Examples of allowed information:

* Non-Coram camera models and manufacturer names, firmware versions,
  capabilities, codec configuration and so on. Everything that's not auth
  info.
* Test data that has been anonymized, such as for demonstrating / regression
  testing camera behaviour / spec non-compliance, and similar.
* References to order-of-magnitude counts / statistics to highlight the
  prevalence of a particular kind of issue

This is not an exhaustive list, use your judgement and ask the user if
necessary.

## Commits and Copyright

* Follow GStreamer commit message conventions (`<element/subsystem>: <summary>`,
  passing `gitlint`) and code formatting (`gst-indent`).
* For copyright headers on new files or upstream-bound contributions, follow
  the existing file's license header and the author's copyright rules (do not
  add proprietary company notices).

## Interacting with GStreamer upstream

The upstream GStreamer org is at gitlab.freedesktop.org/gstreamer. Agents are
not allowed to post issues or merge requests on that instance. Ask your user
for guidance. We have internal routes to upstream agent work. Talk to Nirbheek.
