import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CO2 Impact Predictor",
  description: "Visualize and forecast CO2 emissions by category",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
