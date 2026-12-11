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
    fig.update_layout(height=520,margin=dict(l=65,r=28,t=78,b=110),showlegend=False,
        updatemenus=[dict(type='buttons',direction='left',x=0,y=1.17,xanchor='left',yanchor='top',showactive=False,bgcolor='#242A32',bordercolor='#68717D',font=dict(color='#F5F7FA'),buttons=[
            dict(label='▶ Play',method='animate',args=[None,dict(fromcurrent=False,frame=dict(duration=65,redraw=False),transition=dict(duration=0),mode='immediate')]),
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
    st.markdown('**Diego Alejandro Valera Contreras**')

    # Shared controls outside the tabs: always accessible in either view.
    # No form or submit button; Streamlit recomputes on every slider change.
    st.subheader('Potential parameters')
    left, right = st.columns(2)
    with left:
        V0 = st.slider('Barrier height V₀', min_value=0.0, max_value=20.0,
                       value=10.0, step=0.1, key='height',
                       help='Height of the central rectangular barrier.')
    with right:
        a = st.slider('Barrier half-width a', min_value=0.10, max_value=2.00,
                      value=1.00, step=0.01, key='half_width',
                      help='The barrier spans −a to +a; full width = 2a.')
    model = DoubleWell(a=a, V0=V0)
    sol = model.solve()
    x = np.unique(np.r_[np.linspace(-model.L, model.L, 1201), -a, 0, a])
    st.caption(f'Barrier width 2a = {2*a:.2f} · Walls at ±{model.L:.2f} · b = m = ℏ = 1')

    # Shared energy readout, including small splittings in scientific notation.
    st.latex(r"\Delta E = E_A-E_S")
    st.metric('Energy splitting ΔE', f'{sol.delta:.10e}')
    st.divider()
    stationary, tunneling = st.tabs(['01 · Stationary eigenstates', '02 · Time evolution'])
    with stationary:
        cols = st.columns(3)
        cols[0].metric('Symmetric energy Eₛ', f'{sol.ES:.10f}')
        cols[1].metric('Antisymmetric energy Eₐ', f'{sol.EA:.10f}')
        cols[2].metric('Tunneling period T', f'{sol.period:.6g}' if np.isfinite(sol.period) else 'Unresolved')
        st.plotly_chart(stationary_figure(sol, x), use_container_width=True, key='stationary')
        st.caption(f'Symmetric: {regime(sol.ES, V0)}  |  Antisymmetric: {regime(sol.EA, V0)}')
    with tunneling:
        if sol.delta <= 0 or sol.delta < 1e-13*max(1, sol.EA):
            st.warning('Energy splitting is not reliably resolved at float64 precision. Reduce V₀ or a.')
        else:
            st.plotly_chart(animation_figure(sol, x, 'R'), use_container_width=True, key='animation')


if __name__ == '__main__':
    main()
