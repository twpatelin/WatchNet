/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg:      '#ffffff',
        surface: '#f8fafc',
        border:  '#e2e8f0',
        accent:  '#2563eb',
      },
    },
  },
  plugins: [],
}
