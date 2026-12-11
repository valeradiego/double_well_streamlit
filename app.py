"""Interactive analytical double quantum well — Diego Alejandro Valera Contreras."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
import plotly.graph_objects as go
from plotly.subplots import make_subplots

S_COLOR = '#3979DB'
A_COLOR = '#E58A36'
R_COLOR = '#149C91'
L_COLOR = '#B46AD4'
BARRIER_COLOR = 'rgba(140,145,160,0.13)'


@dataclass(frozen=True)
class DoubleWell:
    a: float = 1.0
    V0: float = 10.0
    b: float = 1.0
    m: float = 1.0
    hbar: float = 1.0

    @property
    def L(self):
        return self.a + self.b

    @property
    def alpha(self):
        return self.hbar**2 / (2*self.m)

    def matching(self, E, parity):
        """k cot(kb) + central log derivative, on the nodeless branch."""
        k = np.sqrt(E/self.alpha)
        z = k*self.b
        outer = (1-z*z/3-z**4/45)/self.b if z < 1e-5 else k/np.tan(z)
        q = np.sqrt(abs(E-self.V0)/self.alpha)
        z = q*self.a
        if E < self.V0:
            inner = q*np.tanh(z) if parity == 'even' else (
                (1+z*z/3-z**4/45)/self.a if z < 1e-5 else q/np.tanh(z))
        elif E > self.V0:
            inner = -q*np.tan(z) if parity == 'even' else (
                (1-z*z/3-z**4/45)/self.a if z < 1e-5 else q/np.tan(z))
        else:
            inner = 0.0 if parity == 'even' else 1/self.a
        return outer + inner

    def energy(self, parity):
        # No poles in the interval: the lowest state of each parity has no
        # additional node on (0,L). The odd state has a node at x=0 only.
        angle = np.pi/2 if parity == 'even' else np.pi
        pole = min(self.alpha*(np.pi/self.b)**2,
                   self.V0+self.alpha*(angle/self.a)**2)
        return pole*brentq(lambda u: self.matching(pole*u, parity), 0.,
                           1-1e-12, xtol=1e-15, rtol=1e-15)

    def shape(self, x, E, parity):
        """Exact piecewise wave function, unnormalized, with u(a)=1."""
        x = np.asarray(x, dtype=float)
        r = np.abs(x)
        u = np.zeros_like(r)
        c = r <= self.a
        w = (r > self.a) & (r < self.L)
        rc = r[c]
        if E < self.V0:
            q = np.sqrt((self.V0-E)/self.alpha)
            # Scaled hyperbolic functions avoid overflow.
            if parity == 'even':
                u[c] = np.exp(q*(rc-self.a))*(1+np.exp(-2*q*rc))/(1+np.exp(-2*q*self.a))
            else:
                u[c] = np.exp(q*(rc-self.a))*np.expm1(-2*q*rc)/np.expm1(-2*q*self.a)
        elif E > self.V0:
            q = np.sqrt((E-self.V0)/self.alpha)
            if parity == 'even':
                u[c] = np.cos(q*rc)/np.cos(q*self.a)
            else:
                u[c] = (rc/self.a)*np.sinc(q*rc/np.pi)/np.sinc(q*self.a/np.pi)
        else:
            u[c] = 1.0 if parity == 'even' else rc/self.a
        k = np.sqrt(E/self.alpha)
        d = self.L-r[w]
        u[w] = (d/self.b)*np.sinc(k*d/np.pi)/np.sinc(k*self.b/np.pi)
        if parity == 'odd':
            u *= np.sign(x)
        return u

    def integral_right(self, f):
        return sum(quad(f, lo, hi, epsabs=1e-11, epsrel=1e-11)[0]
                   for lo, hi in [(0, self.a), (self.a, self.L)])

    def solve(self):
        energies = [self.energy(p) for p in ('even', 'odd')]
        norms = [1/np.sqrt(2*self.integral_right(
            lambda x: float(self.shape(x, E, p)**2)))
            for E,p in zip(energies, ('even','odd'))]
        return Solution(self, *energies, *norms)


@dataclass(frozen=True)
class Solution:
    model: DoubleWell
    ES: float
    EA: float
    NS: float
    NA: float

    @property
    def delta(self):
        return self.EA-self.ES

    @property
    def period(self):
        return 2*np.pi*self.model.hbar/self.delta if self.delta > 0 else np.inf

    def psi_s(self, x):
        return self.NS*self.model.shape(x,self.ES,'even')

    def psi_a(self, x):
        return self.NA*self.model.shape(x,self.EA,'odd')

    def psi_r(self, x):
        return (self.psi_s(x)+self.psi_a(x))/np.sqrt(2)

    def psi_l(self, x):
        return (self.psi_s(x)-self.psi_a(x))/np.sqrt(2)

    def overlap_right(self):
        return self.model.integral_right(lambda x: float(self.psi_s(x)*self.psi_a(x)))

    def probabilities(self, fraction, initial='R'):
        """Localized-state occupations, fraction = t/T."""
        p = np.cos(np.pi*np.asarray(fraction))**2
        return (p, 1-p) if initial == 'R' else (1-p, p)

    def density(self, x, fraction, initial='R'):
        # Relative phase only: the global phase cancels from |Psi|^2.
        sign = 1 if initial == 'R' else -1
        return np.abs((self.psi_s(x)+sign*self.psi_a(x)*np.exp(-2j*np.pi*fraction))/np.sqrt(2))**2


def wave_trace(x,y,name,color,dash='solid'):
    return go.Scatter(x=x,y=y,name=name,mode='lines',line=dict(color=color,width=2.6,dash=dash),
                      hovertemplate='x = %{x:.4f}<br>value = %{y:.6f}<extra>%{fullData.name}</extra>')


def style(fig, height):
    fig.update_layout(height=height, margin=dict(l=55,r=24,t=58,b=50),
                      legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0),
                      hovermode='closest')
    return fig


def shade(fig, model, row=None):
    kw = {} if row is None else {'row':row,'col':1}
    fig.add_vrect(x0=-model.a,x1=model.a,fillcolor=BARRIER_COLOR,line_width=0,layer='below',**kw)
    for edge in (-model.L,model.L):
        fig.add_vline(x=edge,line_width=1.5,line_dash='dot',line_color='gray',**kw)


def stationary_figure(sol, x):
    m=sol.model
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.13,
                     subplot_titles=('Potential and energy levels','Normalized eigenfunctions'))
    fig.add_trace(wave_trace([-m.L,-m.a,-m.a,m.a,m.a,m.L],[0,0,m.V0,m.V0,0,0],'V(x)','#858B98'),row=1,col=1)
    fig.add_trace(wave_trace([-m.L,m.L],[sol.ES]*2,'Eₛ',S_COLOR),row=1,col=1)
    fig.add_trace(wave_trace([-m.L,m.L],[sol.EA]*2,'Eₐ',A_COLOR,'dash'),row=1,col=1)
    fig.add_trace(wave_trace(x,sol.psi_s(x),'ψₛ(x) · symmetric',S_COLOR),row=2,col=1)
    fig.add_trace(wave_trace(x,sol.psi_a(x),'ψₐ(x) · antisymmetric',A_COLOR,'dash'),row=2,col=1)
    for r in (1,2): shade(fig,m,r)
    for edge in (-m.L,m.L):
        fig.add_annotation(x=edge,y=1,xref='x',yref='y domain',text='∞',showarrow=False,yshift=8)
    fig.update_yaxes(title_text='Energy',row=1,col=1)
    fig.update_yaxes(title_text='ψ(x)',zeroline=True,row=2,col=1)
    fig.update_xaxes(title_text='Position x',row=2,col=1,range=[-1.06*m.L,1.06*m.L])
    return style(fig,590)


def localized_figure(sol,x):
    fig=go.Figure([wave_trace(x,sol.psi_r(x),'ψᵣ(x)',R_COLOR),wave_trace(x,sol.psi_l(x),'ψₗ(x)',L_COLOR,'dash')])
    shade(fig,sol.model)
    fig.update_xaxes(title='Position x')
    fig.update_yaxes(title='ψ(x)')
    return style(fig,320)


def probability_figure(sol,initial,cycles,normalized,spatial,fraction):
    f=np.linspace(0,cycles,1001)
    x=f if normalized else f*sol.period
    pr,pl=sol.probabilities(f,initial)
    fig=go.Figure([wave_trace(x,pr,'Pᵣ(t) · right state',R_COLOR),wave_trace(x,pl,'Pₗ(t) · left state',L_COLOR,'dash')])
    if spatial:
        sign=1 if initial=='R' else -1
        p=np.clip(.5+sign*sol.overlap_right()*np.cos(2*np.pi*f),0,1)
        fig.add_trace(wave_trace(x,p,'P(x > 0)',R_COLOR,'dot'))
        fig.add_trace(wave_trace(x,1-p,'P(x < 0)',L_COLOR,'dot'))
    fig.add_vline(x=fraction if normalized else fraction*sol.period,line_color='gray',line_dash='dot')
    fig.update_xaxes(title='Time t/T' if normalized else 'Time t (dimensionless units)')
    fig.update_yaxes(title='Probability',range=[-.035,1.035])
    return style(fig,385)


def density_figure(sol,x,initial,fraction):
    y=sol.density(x,fraction,initial)
    fig=go.Figure(go.Scatter(x=x,y=y,mode='lines',line=dict(color=R_COLOR,width=2.6),fill='tozeroy',name='|Ψ(x,t)|²'))
    shade(fig,sol.model)
    fig.update_xaxes(title='Position x',range=[-sol.model.L,sol.model.L])
    ymax=np.max((np.abs(sol.psi_s(x))+np.abs(sol.psi_a(x)))**2/2)
    fig.update_yaxes(title='Probability density',range=[0,1.08*ymax])
    return style(fig,330)


def animation_figure(sol,x,initial):
    """One period, with native Plotly playback (no server-side animation loop)."""
    fig=density_figure(sol,x,initial,0)
    phases=np.linspace(0,1,61)
    fig.frames=[go.Frame(name=str(i),data=[go.Scatter(y=sol.density(x,f,initial))],traces=[0])
                for i,f in enumerate(phases)]
    steps=[dict(method='animate',label=f'{f:.2f}',args=[[str(i)],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))]) for i,f in enumerate(phases)]
    fig.update_layout(height=430,margin=dict(l=55,r=24,t=58,b=100),
        updatemenus=[dict(type='buttons',direction='left',x=0,y=1.17,xanchor='left',yanchor='top',buttons=[
            dict(label='▶ Play',method='animate',args=[None,dict(fromcurrent=True,frame=dict(duration=65,redraw=False),transition=dict(duration=0),mode='immediate')]),
            dict(label='❚❚ Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])],
        sliders=[dict(active=0,currentvalue=dict(prefix='t/T = '),steps=steps,pad=dict(t=35),x=0,len=1)])
    return fig


def regime(E,V):
    if np.isclose(E,V,rtol=0,atol=1e-10*max(1,abs(V))): return 'E ≈ V₀ · threshold'
    return 'E < V₀ · hyperbolic' if E<V else 'E > V₀ · oscillatory'


def main():
    import streamlit as st
    st.set_page_config(page_title='Quantum Double Well | Diego Valera',page_icon='⚛️',layout='wide')
    st.title('Quantum double well')
    st.markdown('**Diego Alejandro Valera Contreras** · Analytical eigenstates & quantum tunneling')
    st.caption('Exact piecewise Schrödinger solutions · Numerical energy root finding · Interactive time evolution')
    with st.sidebar:
        st.header('Potential parameters')
        V0=st.slider('Barrier height V₀',0.0,20.0,10.0,0.1,help='Height of the central rectangular barrier.')
        a=st.slider('Barrier half-width a',0.10,2.00,1.00,0.01,help='The central barrier extends from −a to +a; total width = 2a.')
        st.markdown(f'**Barrier width:** {2*a:.2f}  \n**Outer walls:** x = ±{a+1:.2f}')
        st.divider()
        st.markdown('**Fixed parameters**')
        st.latex(r'b=1,\quad m=1,\quad \hbar=1')
        st.caption('Dimensionless units. Each outer well has width b; changing a moves the infinite walls.')
        st.latex(r'V(x)=\begin{cases}V_0 & |x|\leq a\\0 & a<|x|<a+b\\\infty & |x|\geq a+b\end{cases}')
    model=DoubleWell(a=a,V0=V0)
    sol=model.solve()
    x=np.unique(np.r_[np.linspace(-model.L,model.L,1201),-a,0,a])
    cols=st.columns(4)
    cols[0].metric('Symmetric energy Eₛ',f'{sol.ES:.10f}')
    cols[1].metric('Antisymmetric energy Eₐ',f'{sol.EA:.10f}')
    cols[2].metric('Energy splitting ΔE',f'{sol.delta:.6e}')
    cols[3].metric('Tunneling period T',f'{sol.period:.6g}' if np.isfinite(sol.period) else 'Unresolved')
    st.caption('All energies and times use consistent dimensionless units. ΔE = Eₐ − Eₛ; T = 2πℏ/ΔE.')
    stationary,tunneling=st.tabs(['01 · Stationary eigenstates','02 · Time evolution / tunneling'])
    with stationary:
        st.subheader('Potential and parity eigenstates')
        st.write('The shaded interval is the central region. Dotted vertical lines are infinitely high walls.')
        st.plotly_chart(stationary_figure(sol,x),use_container_width=True,key='stationary')
        st.caption(f'Symmetric: {regime(sol.ES,V0)}  |  Antisymmetric: {regime(sol.EA,V0)}')
        with st.expander('Analytical method and numerical checks'):
            st.latex(r'\hat H=-\frac{\hbar^2}{2m}\frac{d^2}{dx^2}+V(x)')
            st.markdown('Inside the barrier, the solutions are hyperbolic for $E<V_0$, constant/linear at $E=V_0$, and trigonometric for $E>V_0$. Outside, the exact solution is proportional to $\\sin[k(a+b-|x|)]$.')
            st.latex(r'k\cot(kb)+\left.\frac{\psi\prime_{\rm center}}{\psi_{\rm center}}\right|_{x=a}=0')
            st.write('Brent’s method solves this matching equation on the first pole-free branch for each parity. Normalization uses quadrature of the exact functions, not a discretized Hamiltonian.')
            ns=2*model.integral_right(lambda z: float(sol.psi_s(z)**2))
            na=2*model.integral_right(lambda z: float(sol.psi_a(z)**2))
            st.write(f'Norms: {ns:.12f}, {na:.12f}; full-domain overlap: 0 by parity.')
            st.write(f'Matching residuals: {model.matching(sol.ES,"even"):.2e}, {model.matching(sol.EA,"odd"):.2e}.')
    with tunneling:
        st.subheader('Localized right and left states')
        st.latex(r'\psi_R=\frac{\psi_S+\psi_A}{\sqrt{2}},\qquad\psi_L=\frac{\psi_S-\psi_A}{\sqrt{2}}')
        st.plotly_chart(localized_figure(sol,x),use_container_width=True,key='localized')
        if sol.delta <= 0 or sol.delta < 1e-13*max(1,sol.EA):
            st.warning('Energy splitting is not reliably resolved at float64 precision. Reduce the barrier height or width to study time evolution.')
            return
        st.subheader('Tunneling oscillations')
        c1,c2,c3=st.columns(3)
        initial=c1.radio('Initial state',['R','L'],horizontal=True,format_func=lambda s:'Right |R⟩' if s=='R' else 'Left |L⟩')
        cycles=c2.slider('Periods to display',1,5,2)
        normalized=c3.radio('Time axis',['Physical t','Normalized t/T'],horizontal=True)=='Normalized t/T'
        spatial=st.checkbox('Also show spatial probabilities P(x > 0) and P(x < 0)',value=False)
        fraction=st.slider('Inspect time t/T',0.0,float(cycles),0.0,0.01,help='Move the cursor through the probability plot and inspect the density below.')
        pr,pl=sol.probabilities(fraction,initial)
        pcols=st.columns(4)
        pcols[0].metric('Pᵣ(t)',f'{pr:.4f}')
        pcols[1].metric('Pₗ(t)',f'{pl:.4f}')
        pcols[2].metric('Selected time t',f'{fraction*sol.period:.6g}')
        pcols[3].metric('First transfer T/2',f'{sol.period/2:.6g}')
        st.plotly_chart(probability_figure(sol,initial,cycles,normalized,spatial,fraction),use_container_width=True,key='probabilities')
        if initial=='R':
            st.latex(r'P_R(t)=\cos^2\left(\frac{\Delta E t}{2\hbar}\right),\quad P_L(t)=\sin^2\left(\frac{\Delta E t}{2\hbar}\right)')
        else:
            st.latex(r'P_R(t)=\sin^2\left(\frac{\Delta E t}{2\hbar}\right),\quad P_L(t)=\cos^2\left(\frac{\Delta E t}{2\hbar}\right)')
        st.caption('R/L occupations are projections onto localized states, not exactly the probabilities in the right/left spatial halves for a finite barrier.')
        st.subheader('Spatial probability density at the selected time')
        st.plotly_chart(density_figure(sol,x,initial,fraction),use_container_width=True,key='density')
        st.latex(r'|\Psi(x,t)|^2=\frac{\psi_S^2+\psi_A^2}{2}\;'+('+' if initial=='R' else '-')+r'\;\psi_S\psi_A\cos(\Delta E t/\hbar)')
        st.subheader('Animate one complete tunneling period')
        st.caption('Play, pause, or scrub the animation independently of the time slider above. Playback speed is illustrative; the physical period is reported above.')
        st.plotly_chart(animation_figure(sol,x,initial),use_container_width=True,key='animation')
    st.divider()
    st.caption('Diego Alejandro Valera Contreras · Quantum mechanics interactive simulation')


if __name__=='__main__':
    main()
