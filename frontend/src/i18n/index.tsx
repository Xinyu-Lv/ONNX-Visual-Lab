import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { zhCN, type I18nKey } from "./zh-CN";
import { en } from "./en";

export type { I18nKey };
export type Lang = "zh-CN" | "en";

const STORAGE_KEY = "oxlab_lang";

function detectInitialLang(): Lang {
  try {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("lang");
    if (q) {
      return q.toLowerCase().startsWith("en") ? "en" : "zh-CN";
    }
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "en" || saved === "zh-CN") return saved;
  } catch {
    // ignore
  }
  return "zh-CN";
}

interface I18nContextValue {
  lang: Lang;
  setLang: (next: Lang) => void;
  t: (key: I18nKey, params?: Record<string, string | number>) => string;
}

const I18nContext = createContext<I18nContextValue>({
  lang: "zh-CN",
  setLang: () => {},
  t: (k) => zhCN[k],
});

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<Lang>(detectInitialLang);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.title = lang === "en" ? en.appTitle : zhCN.appTitle;
  }, [lang]);

  const t = useCallback(
    (key: I18nKey, params?: Record<string, string | number>): string => {
      const dict = lang === "en" ? en : zhCN;
      let text: string = dict[key] ?? zhCN[key] ?? key;
      if (params) {
        for (const [pk, pv] of Object.entries(params)) {
          text = text.replaceAll(`{${pk}}`, String(pv));
        }
      }
      return text;
    },
    [lang]
  );

  return <I18nContext.Provider value={{ lang, setLang, t }}>{children}</I18nContext.Provider>;
};

export function useI18n(): I18nContextValue {
  return useContext(I18nContext);
}
