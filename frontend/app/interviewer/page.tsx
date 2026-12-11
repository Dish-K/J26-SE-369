import type { Metadata } from "next";
import Link from "next/link";

import InterviewerDesk from "./InterviewerDesk";

export const metadata: Metadata = {
  title: "Interviewer",
  description: "CodeTrace interviewer page: send questions to a candidate's editor.",
};

export default function InterviewerPage() {
  return (
    <div className="placeholder-page">
      <header className="placeholder-header page-gutter">
        <Link className="wordmark" href="/" aria-label="CodeTrace home">
          CodeTrace<span className="wordmark-period">.</span>
        </Link>
        <Link className="text-link" href="/">
          Back to home <span aria-hidden="true">↗</span>
        </Link>
      </header>
      <main className="placeholder-main page-gutter">
        <InterviewerDesk />
      </main>
    </div>
  );
}
