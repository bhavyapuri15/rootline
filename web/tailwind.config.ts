import type { Config } from 'tailwindcss'

/**
 * Rootline design tokens, taken from the design system and mock-up exports in design/mockups/
 * (design-system.md, login/, diagnose/, run-trace/). Loaded by src/index.css via @config.
 */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        primary: { DEFAULT: '#0f4c81', hover: '#0c406d', soft: '#e7eef5' }, // deep industrial blue
        secondary: { DEFAULT: '#0e7c66' }, // teal: confirmed, success
        tertiary: { DEFAULT: '#b45309' }, // amber: warnings, abstention, prototype banner
        neutral: { DEFAULT: '#475569' },
        danger: { DEFAULT: '#b91c1c' },
        page: '#f6f7f8', // page background of the exports
        line: '#e2e8f0', // 1 px card borders (slate-200)
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', '"Public Sans"', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['"Public Sans"', '"IBM Plex Sans"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      fontSize: {
        micro: ['11px', { lineHeight: '16px' }], // chips, table headers
      },
      spacing: {
        sidebar: '15rem', // w-60
        header: '3.5rem', // h-14
        row: '2.25rem', // 36 px table and timeline rows
      },
      maxWidth: {
        content: '1280px',
      },
      borderRadius: {
        DEFAULT: '4px', // roundness 4
        sm: '2px',
        lg: '6px',
      },
      boxShadow: {
        card: '0 1px 2px rgba(15, 23, 42, 0.06)', // hover only
      },
    },
  },
} satisfies Config
