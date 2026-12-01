# Ask Defang (retired)

Ask Defang is being retired. Users can [connect their own coding agent to Defang](https://docs.defang.io/docs/ask), including through the Defang MCP server and agent skills.

This repository retains the historical chatbot and its Compose file for the controlled teardown. The former automatic application deployment is replaced by a static compatibility site. The root page sends visitors to the agent documentation; `/data/knowledge_base.json` and `/data/samples_examples.json` remain available for older CLI versions. New CLI versions download these resources directly from `https://docs.defang.io/data/`.

The documentation build generates the files from the current docs, CLI reference and samples, and publishes them on GitHub Pages. The workflow in this repository copies them from the docs site every six hours, on main pushes, or on manual dispatch. It validates both before publishing; a failed refresh leaves the previous site intact.

The planned Azure migration is cancelled; do not deploy the chatbot to Azure. Remove its unused federated credential through the infrastructure stack.

## Cutover

1. Deploy the documentation build changes and verify both `https://docs.defang.io/data/knowledge_base.json` and `https://docs.defang.io/data/samples_examples.json` are valid, nonempty JSON arrays. Publish the static compatibility workflow and confirm it succeeds.
2. A repository administrator must enable GitHub Pages for this repository using the `gh-pages` branch. The current `ask.defang.io` CAA record permits only `amazon.com`; add `letsencrypt.org` while retaining Amazon before the cutover, as required for [GitHub Pages HTTPS](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/troubleshooting-custom-domains-and-github-pages#https-errors). Configure the custom domain, then replace the existing address records with GitHub Pages address records (a CNAME cannot coexist with the same-name CAA record). HTTPS certificate issuance may take time after DNS changes, so plan for a possible interruption to older CLI downloads and preserve the old records for rollback. Enable HTTPS when ready; do not remove the old service during this step.
3. Verify HTTPS on the old domain, the browser redirect, and both exact `/data/*.json` URLs with an existing CLI. Only then deprovision the old AWS `docs-chatbot` project and its app, Redis, Discord bot and managed LLM resources. Confirm the AWS stack, project, account and region before running teardown; retain the stack state until resource removal succeeds. Disable any separate Discord and Intercom integrations and monitoring that still target the retired endpoint.
4. Confirm the retired service is gone and recheck both legacy URLs and the static refresh workflow. Keep the old domain and static compatibility files available for released CLI versions.

## Azure Static Web Apps alternative

The cancelled Azure migration was for the chatbot services, not a static compatibility site. [Azure Static Web Apps](https://learn.microsoft.com/en-us/azure/static-web-apps/configuration) could instead serve the same two JSON files and return an HTTP redirect for `/`. It supports [TXT domain validation before moving traffic](https://learn.microsoft.com/en-us/azure/static-web-apps/custom-domain#zero-downtime-migration), but certificate readiness, the existing CAA restriction, DNS changes and both legacy URLs must still be verified before retiring the old service. This repository currently implements GitHub Pages, not an Azure deployment.

Azure's [free plan](https://azure.microsoft.com/en-us/pricing/details/app-service/static/) has no SLA, includes 100 GB per subscription per month and stops serving sites that exceed its quotas; Microsoft describes it as intended for hobbies/personal projects. Check production requirements and shared subscription usage before selecting a tier. GitHub Pages has a [soft 100 GB monthly bandwidth limit](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).
