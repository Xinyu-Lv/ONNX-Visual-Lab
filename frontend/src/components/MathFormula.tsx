import React, { useMemo } from "react";
import katex from "katex";

interface MathFormulaProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
}

export const MathFormula: React.FC<MathFormulaProps> = ({ latex, displayMode = false, className = "" }) => {
  const html = useMemo(() => {
    if (!latex) return "";
    try {
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return latex;
    }
  }, [latex, displayMode]);

  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
};
