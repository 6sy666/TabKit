import { defineConfig } from 'vitepress'
import { preparePages, repository, resolveLink, sidebar, sourceLink } from './pages.mts'

preparePages()

export default defineConfig({
  title: 'TabKit',
  description: 'Define, train, and run tabular foundation models in PyTorch.',
  base: '/TabKit/',
  srcDir: '.pages',
  outDir: '../site',
  // VitePress 1 uses an absolute URL for its search index during hot reload.
  vite: { resolve: { alias: { '/@localSearchIndex': '@localSearchIndex' } } },
  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: '/TabKit/tabkit-icon.svg' }]],
  sitemap: { hostname: 'https://lamda-tabular.github.io/TabKit/' },
  transformPageData(page) {
    page.frontmatter.source = sourceLink(page.relativePath)
  },
  themeConfig: {
    logo: '/tabkit-icon.svg',
    nav: [
      { text: 'Guides', link: '/guides.html' },
      { text: 'Models', link: '/models.html' },
      { text: 'Training', link: '/trainer.html', activeMatch: '^/(trainer|finetuning|develop-a-model)' },
      { text: 'Benchmarks', link: '/benchmarks.html', activeMatch: '^/(benchmarks|tabarena|talent)' },
    ],
    sidebar,
    outline: { level: [2, 3] },
    search: {
      provider: 'local',
      options: { translations: { button: { buttonText: 'Search docs', buttonAriaLabel: 'Search docs' } } },
    },
    socialLinks: [{ icon: 'github', link: repository }],
    editLink: { pattern: page => page.frontmatter.source, text: 'View source on GitHub' },
    footer: {
      message: `<a href="${repository}">TabKit</a> · LAMDA-Tabular · <a href="${repository}/blob/main/LICENSE">Apache 2.0</a>`,
    },
  },
  markdown: {
    config(md) {
      md.core.ruler.after('inline', 'repository-links', state => {
        for (const block of state.tokens) {
          for (const token of block.children ?? []) {
            if (token.type !== 'link_open' && token.type !== 'image') continue
            const key = token.type === 'image' ? 'src' : 'href'
            const url = token.attrGet(key)
            if (url) token.attrSet(key, resolveLink(state.env.relativePath, url))
          }
        }
      })
    },
  },
})
