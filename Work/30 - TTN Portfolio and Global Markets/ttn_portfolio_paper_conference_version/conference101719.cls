\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{conference101719}[2026/02/19 Conference template class]

\LoadClass[10pt,twocolumn]{article}

\RequirePackage[margin=0.75in]{geometry}
\RequirePackage{setspace}
\RequirePackage{titlesec}

\setlength{\columnsep}{0.24in}
\setlength{\parindent}{1em}
\setlength{\parskip}{0pt}
\setstretch{0.98}

\titleformat{\section}{\normalfont\bfseries\fontsize{11}{13}\selectfont}{\thesection.}{0.4em}{}
\titleformat{\subsection}{\normalfont\bfseries\fontsize{10}{12}\selectfont}{\thesubsection.}{0.4em}{}
\titleformat{\subsubsection}{\normalfont\itshape\fontsize{10}{12}\selectfont}{\thesubsubsection.}{0.4em}{}

\titlespacing*{\section}{0pt}{1.2ex plus 0.2ex minus 0.1ex}{0.8ex}
\titlespacing*{\subsection}{0pt}{1.0ex plus 0.2ex minus 0.1ex}{0.6ex}
\titlespacing*{\subsubsection}{0pt}{0.8ex plus 0.1ex minus 0.1ex}{0.4ex}

\renewcommand{\maketitle}{%
  \begin{center}
    {\LARGE\bfseries \@title \par}
    \vspace{0.7em}
    {\normalsize \@author \par}
    \vspace{0.3em}
    {\small \@date \par}
    \vspace{0.8em}
  \end{center}
}

