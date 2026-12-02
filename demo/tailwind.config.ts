import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        vf: {
          bg: "#05080a",
          panel: "#0b1210",
          panel2: "#0f1815",
          border: "#1c2b26",
          green: "#39ff8f",
          greendim: "#1f7a4c",
          amber: "#ffb84d",
          red: "#ff4d4d",
          textdim: "#7d918a",
        },
      },
      fontFamily: {
        grotesk: [
          '"Space Grotesk"',
          "Segoe UI",
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
        inter: [
          '"Inter"',
          "Segoe UI",
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
      },
      boxShadow: {
        glow: "0 0 24px rgba(57, 255, 143, 0.25)",
      },
    },
  },
  plugins: [],
};
export default config;
