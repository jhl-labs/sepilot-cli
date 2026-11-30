import { defineConfig } from 'tsup'

export default defineConfig({
  entry: ['src/index.ts', 'src/lib.ts'],
  format: ['esm'],
  dts: true,
  sourcemap: false,
  minify: true,
  clean: true,
  splitting: false,
  noExternal: [/@sepilotd\/api-client/, /@sepilotd\/core/, /@sepilotd\/presentation/, /^ink(\/|$)/, /^react(\/|$)/, /^cli-highlight$/, /^chalk$/],
  esbuildPlugins: [
    {
      name: 'stub-react-devtools-core',
      setup(build) {
        build.onResolve({ filter: /^react-devtools-core$/ }, () => ({
          path: 'react-devtools-core',
          namespace: 'sepilot-react-devtools-stub',
        }))
        build.onLoad({ filter: /.*/, namespace: 'sepilot-react-devtools-stub' }, () => ({
          contents: 'export default { connectToDevTools() {} }\n',
          loader: 'js',
        }))
      },
    },
  ],
  banner: {
    js: [
      '#!/usr/bin/env node',
      "import { createRequire as __sepilotCreateRequire } from 'node:module';",
      'const require = __sepilotCreateRequire(import.meta.url);',
    ].join('\n'),
  },
  esbuildOptions(options) {
    options.jsx = 'automatic'
  },
})
